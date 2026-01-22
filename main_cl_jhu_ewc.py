"""
基于EWC的持续学习改进版本，加入知识蒸馏

主要改进：
1. 在训练新域t时，对已学旧域d∈{0..t-1}使用"旧模型(teacher)"在新域输入上生成"软密度图"
2. 新模型(学生)在共享干路中间层和输出对教师模型做L2蒸馏
3. 使用EWCWithKD类保存每个域的教师模型，并在后续训练中提供知识蒸馏
4. 集成知识蒸馏损失(中间层特征蒸馏 + 输出密度图蒸馏)到训练过程中

知识蒸馏流程：
- 对于新域t，使用所有已训练域{0..t-1}的教师模型生成软标签
- 计算学生模型与每个教师模型的中间层L2损失和输出L2损失
- 将蒸馏损失与原始任务损失和EWC正则化损失结合

使用示例：
python main_cl_jhu_ewc.py --datasets fog,snow,stadium,street --model_type final --epochs_per_task 10 --kd_lambda 5.0 --ewc_lambda 15.0
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import argparse
import time
import copy
import random
import numpy as np
import yaml
import torch.nn.functional as F
from os.path import join

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from clearml import Task

from models.models import DGModel_mem, DGModel_final, DGModel_base
from datasets.den_dataset import DensityMapDataset
from datasets.jhu_domain_dataset import JHUDomainDataset
from trainers.dgtrainer import DGTrainer
from tqdm import tqdm
from utils.misc import seed_worker, get_seeded_generator, seed_everything
from main_cl_jhu import (CustomClearML, IndexedDataset, get_dataset, 
                        get_loss, get_model, compute_count_loss)

# ================= 知识蒸馏损失类 ===================
class KnowledgeDistillationLoss:
    def __init__(self, temperature=4.0, alpha=0.7):
        """
        知识蒸馏损失
        Args:
            temperature: 蒸馏温度，用于软化概率分布
            alpha: 蒸馏损失权重
        """
        self.temperature = temperature
        self.alpha = alpha
        
    def compute_intermediate_kd_loss(self, student_features, teacher_features):
        """
        计算中间层特征的L2蒸馏损失
        Args:
            student_features: 学生模型的中间特征 list of tensors
            teacher_features: 教师模型的中间特征 list of tensors
        Returns:
            L2蒸馏损失
        """
        if student_features is None or teacher_features is None:
            # 返回一个与学生特征设备匹配的零张量
            device = student_features[0].device if student_features and len(student_features) > 0 else 'cuda'
            return torch.tensor(0.0, device=device)
            
        kd_loss = 0.0
        num_layers = 0
        
        for s_feat, t_feat in zip(student_features, teacher_features):
            if s_feat is None or t_feat is None:
                continue
                
            if s_feat.shape != t_feat.shape:
                # 如果形状不匹配，使用插值对齐
                t_feat = F.interpolate(t_feat, size=s_feat.shape[2:], mode='bilinear', align_corners=False)
                if s_feat.shape[1] != t_feat.shape[1]:
                    # 通道数不匹配时跳过
                    continue
            
            # L2蒸馏损失
            kd_loss += F.mse_loss(s_feat, t_feat.detach())
            num_layers += 1
            
        return kd_loss / max(num_layers, 1)
    
    def compute_output_kd_loss(self, student_outputs, teacher_outputs):
        """
        计算输出密度图的L2蒸馏损失
        Args:
            student_outputs: 学生模型输出密度图 (B, 1, H, W) 或者包含密度图的元组
            teacher_outputs: 教师模型输出密度图 (B, 1, H, W)
        Returns:
            输出蒸馏损失
        """
        if student_outputs is None or teacher_outputs is None:
            # 返回一个零张量
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            if hasattr(student_outputs, 'device'):
                device = student_outputs.device
            elif hasattr(teacher_outputs, 'device'):
                device = teacher_outputs.device
            return torch.tensor(0.0, device=device)
        
        # 处理student_outputs可能是tuple的情况
        if isinstance(student_outputs, (tuple, list)):
            # 如果是tuple/list，取第一个元素（通常是主要的密度图输出）
            student_outputs = student_outputs[0]
        
        # 处理teacher_outputs可能是tuple的情况
        if isinstance(teacher_outputs, (tuple, list)):
            teacher_outputs = teacher_outputs[0]
            
        if student_outputs.shape != teacher_outputs.shape:
            teacher_outputs = F.interpolate(teacher_outputs, size=student_outputs.shape[2:], 
                                          mode='bilinear', align_corners=False)
        
        # 对密度图进行L2蒸馏
        return F.mse_loss(student_outputs, teacher_outputs.detach())

# ================= EWC工具类（扩展为支持知识蒸馏） ===================
class EWCWithKD:
    def __init__(self, model, dataloader, device, task_id, fisher_sample_num=200):
        self.teacher_model = copy.deepcopy(model)  # 保存教师模型
        self.teacher_model.eval()  # 教师模型设为评估模式
        self.device = device
        self.task_id = task_id  # 记录对应的任务ID
        self.fisher_sample_num = fisher_sample_num
        
        # 排除DSBN参数，只保留共享的卷积权重
        self.params = {n: p.clone().detach() for n, p in self.teacher_model.named_parameters() 
                      if p.requires_grad and not self._is_dsbn_param(n)}
        self.fisher = self._compute_fisher(dataloader)
        
    def _is_dsbn_param(self, param_name):
        """判断参数是否为DSBN专属参数"""
        dsbn_keywords = ['bn.weight', 'bn.bias', 'bn.running_mean', 'bn.running_var', 'bn.num_batches_tracked']
        return any(keyword in param_name for keyword in dsbn_keywords) and 'DomainSpecificBatchNorm2d' in str(type(self.teacher_model))

    def _compute_fisher(self, dataloader):
        # 只为非DSBN参数计算Fisher信息
        fisher = {n: torch.zeros_like(p, device=self.device) for n, p in self.teacher_model.named_parameters() 
                 if p.requires_grad and not self._is_dsbn_param(n)}
        self.teacher_model.eval()
        count = 0
        for i, batch in enumerate(dataloader):
            if count >= self.fisher_sample_num:
                break
            images, imgs2, gt_datas = batch
            images = images.to(self.device)
            imgs2 = imgs2.to(self.device)
            gt_cmaps = gt_datas[-1].to(self.device)
            self.teacher_model.zero_grad()
            
            # 设置教师模型的域
            self.teacher_model.set_domain(self.task_id)
            outputs = self.teacher_model.forward_train(images, imgs2, gt_cmaps)
            # 只用主损失
            if isinstance(outputs, (tuple, list)):
                loss = outputs[-1] if isinstance(outputs[-1], torch.Tensor) else outputs[0]
            else:
                loss = outputs
            loss = loss.mean()
            loss.backward()
            for n, p in self.teacher_model.named_parameters():
                if p.grad is not None and p.requires_grad and not self._is_dsbn_param(n):
                    fisher[n] += p.grad.detach() ** 2
            count += 1
        for n in fisher:
            fisher[n] /= max(count, 1)
        return fisher

    def penalty(self, model):
        loss = 0
        for n, p in model.named_parameters():
            if n in self.fisher:
                _loss = self.fisher[n] * (p - self.params[n]) ** 2
                loss += _loss.sum()
        return loss
    
    def generate_teacher_outputs(self, images, imgs2=None):
        """
        使用教师模型在新域输入上生成软密度图和中间特征
        Args:
            images: 新域的输入图像
            imgs2: 新域的输入图像2（如果有）
        Returns:
            teacher_outputs: 教师模型的输出密度图
            teacher_features: 教师模型的中间特征
        """
        with torch.no_grad():
            self.teacher_model.eval()
            self.teacher_model.set_domain(self.task_id)  # 设置为旧域
            
            try:
                # 先获取中间特征
                y_cat, x3 = self.teacher_model.forward_fe(images, self.task_id)
                teacher_features = [y_cat, x3]
                
                # 获取输出 - 使用标准前向传播避免复杂性
                teacher_outputs = self.teacher_model.forward(images)
                
                # 如果需要两个输出（比如dmaps1和dmaps2），复制一个
                if imgs2 is not None:
                    # 为第二张图像也生成输出
                    teacher_outputs2 = self.teacher_model.forward(imgs2)
                    teacher_outputs = (teacher_outputs, teacher_outputs2)
                
                # 验证输出不为None
                if teacher_outputs is None:
                    raise ValueError("Teacher model returned None outputs")
                
                if isinstance(teacher_outputs, (tuple, list)):
                    for i, output in enumerate(teacher_outputs):
                        if output is None:
                            raise ValueError(f"Teacher output {i} is None")
                
                return teacher_outputs, teacher_features
                
            except Exception as e:
                print(f"Error in generate_teacher_outputs for task {self.task_id}: {e}")
                print(f"Images shape: {images.shape if images is not None else 'None'}")
                print(f"imgs2 shape: {imgs2.shape if imgs2 is not None else 'None'}")
                print(f"Teacher model type: {type(self.teacher_model)}")
                import traceback
                traceback.print_exc()
                # 返回None，让调用方处理
                return None, None

# =================== 主训练流程 =====================
def ewc_kd_train_and_evaluate_trial(cfg, args, device, master_seed):
    random.seed(master_seed)
    torch.manual_seed(master_seed)
    seed_everything(master_seed)

    datasets_list = args.datasets.split(',')
    from main_cl_jhu import create_crowd_counting_tasks
    tasks_train, tasks_val, tasks_test = create_crowd_counting_tasks(cfg)

    model_params = cfg['model']['params'] if 'params' in cfg['model'] else {}
    
    # 添加DSBN参数
    num_domains = len(tasks_train)  # 域数量等于任务数量
    model_params['num_domains'] = num_domains
    model_params['use_dsbn'] = True  # 启用DSBN
    
    if args.model_type == 'mem':
        model = DGModel_mem(**model_params).to(device)
    elif args.model_type == 'final':
        model = DGModel_final(**model_params).to(device)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
        
    print(f"Model initialized with DSBN for {num_domains} domains")

    clearml_logger = None
    if args.use_clearml and Task.current_task():
        clearml_logger = Task.current_task().get_logger()

    log_para = cfg.get('log_para', 1000)
    patch_size = cfg.get('patch_size', 10000)
    mode = cfg.get('mode', 'final')
    trainer = DGTrainer(
        seed=master_seed,
        version=cfg.get('version', 'cl'),
        device=device,
        log_para=log_para,
        patch_size=patch_size,
        mode=mode
    )

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = get_loss()
    generator = get_seeded_generator(cfg['seed'])

    best_perf_each_task = [{'mae': float('inf'), 'rmse': float('inf')} for _ in range(len(tasks_train))]
    final_perf_each_task = [{'mae': float('inf'), 'rmse': float('inf')} for _ in range(len(tasks_train))]

    os.makedirs('checkpoints/ewc_dsbn', exist_ok=True)
    print(f"Number of training epochs for each Task: {args.epochs_per_task}")

    ewc_list = []
    ewc_lambda = args.ewc_lambda  # EWC正则化权重
    kd_lambda = args.kd_lambda    # 知识蒸馏损失权重
    print(f"EWC lambda: {ewc_lambda}, KD lambda: {kd_lambda}")
    
    # 初始化知识蒸馏损失计算器
    kd_loss_fn = KnowledgeDistillationLoss(temperature=4.0, alpha=0.7)

    for task_id in range(len(tasks_train)):
        print(f"\n=== Train Task {task_id} ({datasets_list[task_id]}) ===")
        
        # 设置模型当前域为当前任务ID
        model.set_domain(task_id)
        print(f"Set model domain to {task_id}")
        
        dataset, collate_fn = tasks_train[task_id]
        task_loader = DataLoader(dataset, collate_fn=collate_fn, **{**cfg['train_loader'], 'pin_memory': False}, worker_init_fn=seed_worker, generator=generator)

        for epoch in range(args.epochs_per_task):
            model.train()
            epoch_loss = 0.0
            num_batches = 0
            for batch in tqdm(task_loader, desc=f"Task {task_id} Epoch {epoch+1}"):
                try:
                    images, imgs2, gt_datas = batch
                    images = images.to(device)
                    imgs2 = imgs2.to(device)
                    gt_cmaps = gt_datas[-1].to(device)

                    optimizer.zero_grad()
                    # 只用常规损失，domain_id会通过model.set_domain自动传递
                    dmaps1, dmaps2, cmaps1, cmaps2, cerrmap, loss_con, loss_err = model.forward_train(images, imgs2, gt_cmaps)
                    loss_den = compute_count_loss(criterion, dmaps1, gt_datas, device=device, log_para=log_para) + \
                             compute_count_loss(criterion, dmaps2, gt_datas, device=device, log_para=log_para)
                    loss_cls = F.binary_cross_entropy(cmaps1, gt_cmaps) + F.binary_cross_entropy(cmaps2, gt_cmaps)
                    loss_total = loss_den + 10 * loss_cls + 10 * loss_con

                    # EWC penalty
                    if len(ewc_list) > 0:
                        ewc_penalty = sum([ewc.penalty(model) for ewc in ewc_list])
                        loss_total = loss_total + ewc_lambda * ewc_penalty
                    
                    # 知识蒸馏损失 - 对已学过的旧域应用 (只在task_id > 0时应用)
                    kd_loss_total = 0.0
                    if len(ewc_list) > 0 and task_id > 0:
                        for ewc in ewc_list:
                            try:
                                # 使用旧域的教师模型在新域输入上生成软密度图和中间特征
                                teacher_outputs, teacher_features = ewc.generate_teacher_outputs(images, imgs2)
                                
                                # 检查是否成功获取教师输出
                                if teacher_outputs is None or teacher_features is None:
                                    continue
                                
                                # 获取学生模型的中间特征
                                y_cat, x3 = model.forward_fe(images, task_id)
                                student_features = [y_cat, x3]
                                
                                # 计算中间层知识蒸馏损失
                                kd_intermediate_loss = kd_loss_fn.compute_intermediate_kd_loss(student_features, teacher_features)
                                
                                # 计算输出密度图知识蒸馏损失
                                if isinstance(teacher_outputs, (tuple, list)) and len(teacher_outputs) >= 2:
                                    # 对两个输出都计算蒸馏损失
                                    kd_output_loss = kd_loss_fn.compute_output_kd_loss(dmaps1, teacher_outputs[0]) + \
                                                   kd_loss_fn.compute_output_kd_loss(dmaps2, teacher_outputs[1])
                                else:
                                    # 单一输出
                                    kd_output_loss = kd_loss_fn.compute_output_kd_loss(dmaps1, teacher_outputs)
                                
                                single_kd_loss = kd_intermediate_loss + kd_output_loss
                                kd_loss_total += single_kd_loss
                                
                            except Exception as e:
                                print(f"知识蒸馏计算出错 (teacher task {ewc.task_id}): {e}")
                                import traceback
                                traceback.print_exc()
                                continue
                        
                        # 将知识蒸馏损失加入总损失
                        if kd_loss_total > 0:
                            loss_total = loss_total + kd_lambda * kd_loss_total
                            # 可选：记录知识蒸馏损失的大小（仅在第一个batch时打印）
                            if num_batches == 0:
                                print(f"应用知识蒸馏：KD Loss = {kd_loss_total:.4f}, Teachers = {len(ewc_list)}")

                    loss_total.backward()
                    optimizer.step()
                    epoch_loss += loss_total.item()
                    num_batches += 1
                except Exception as e:
                    print(f"批处理时出错: {e}")
                    if "CUDA" in str(e):
                        print("CUDA错误，尝试清理内存并继续")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    continue
            # 记录每个epoch的损失
            avg_epoch_loss = epoch_loss / max(1, num_batches)
            print(f"Task {task_id} Epoch {epoch+1}/{args.epochs_per_task}, Avg Loss: {avg_epoch_loss:.4f}")
            
            if clearml_logger:
                clearml_logger.report_scalar(
                    title=f"Task_{task_id}_Loss",
                    series="Train", 
                    value=avg_epoch_loss,
                    iteration=epoch
                )
            # 验证
            print(f"Val Task {task_id}...")
            val_dataset, collate_fn = tasks_val[task_id]
            val_loader = DataLoader(val_dataset, **{**cfg['val_loader'], 'pin_memory': False})
            model.eval()
            mae_sum = 0
            mse_sum = 0
            val_count = 0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="evaling", leave=False):
                    try:
                        mae, metrics = trainer.val_step(model, batch)
                        mae_sum += mae
                        mse_sum += metrics['mse']
                        val_count += 1
                        if val_count <= 2:
                            print(f"Sample {val_count}: MAE={mae:.2f}, MSE={metrics['mse']:.2f}")
                    except Exception as e:
                        print(f"error: {e}")
                        import traceback
                        traceback.print_exc()
                        continue
            if val_count > 0:
                perf_current = {
                    'mae': mae_sum / val_count,
                    'rmse': np.sqrt(mse_sum / val_count)
                }
                if perf_current['mae'] < best_perf_each_task[task_id]['mae']:
                    best_perf_each_task[task_id] = perf_current
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'task_id': task_id,
                        'mae': perf_current['mae'],
                        'rmse': perf_current['rmse']
                    }, f'checkpoints/ewc_dsbn/task_{task_id}_best.pth')
                    print(f"保存任务 {task_id} 的最佳模型，MAE: {perf_current['mae']:.2f}")
                print(f"  Epoch {epoch+1}/{args.epochs_per_task}, Task {task_id}, MAE = {perf_current['mae']:.2f}, RMSE = {perf_current['rmse']:.2f}")
                if clearml_logger:
                    clearml_logger.report_scalar(
                        title=f"Task_{task_id}_MAE",
                        series="Validation",
                        value=perf_current['mae'],
                        iteration=epoch
                    )
                    clearml_logger.report_scalar(
                        title=f"Task_{task_id}_RMSE",
                        series="Validation",
                        value=perf_current['rmse'],
                        iteration=epoch
                    )
        # 训练完当前任务，保存EWC和教师模型
        print(f"计算EWC Fisher信息矩阵并保存教师模型...")
        ewc = EWCWithKD(model, task_loader, device, task_id)
        ewc_list.append(ewc)
        print(f"=== Task {task_id} ({datasets_list[task_id]}) training completed ===")
        print(f"Best validation performance - MAE: {best_perf_each_task[task_id]['mae']:.2f}, RMSE: {best_perf_each_task[task_id]['rmse']:.2f}")

    # 最终评估所有Task
    print("\n=== All tasks are finally evaluated ===")
    print("\n=== Best validation performance for each task ===")
    for task_id in range(len(tasks_train)):
        print(f"Task {task_id} ({datasets_list[task_id]}) - Best MAE: {best_perf_each_task[task_id]['mae']:.2f}, Best RMSE: {best_perf_each_task[task_id]['rmse']:.2f}")
    for task_id in range(len(tasks_train)):
        print(f"\nEvaluating Task {task_id} ({datasets_list[task_id]}) on test set...")
        
        # 设置模型域为对应的任务ID
        model.set_domain(task_id)
        
        test_dataset, test_collate_fn = tasks_test[task_id]
        test_loader = DataLoader(test_dataset, **{**cfg['test_loader'], 'pin_memory': False})
        model.eval()
        mae_sum = 0
        mse_sum = 0
        test_count = 0
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="evaluating", leave=False):
                try:
                    metrics = trainer.test_step(model, batch)
                    mae_sum += metrics['mae']
                    mse_sum += metrics['mse']
                    test_count += 1
                    if test_count <= 2:
                        print(f"Sample {test_count}: MAE={metrics['mae']:.2f}, MSE={metrics['mse']:.2f}")
                except Exception as e:
                    print(f"error: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        if test_count > 0:
            final_perf = {
                'mae': mae_sum / test_count,
                'rmse': np.sqrt(mse_sum / test_count)
            }
            final_perf_each_task[task_id] = final_perf
            print(f"MAE = {final_perf['mae']:.2f}, RMSE = {final_perf['rmse']:.2f}")
            if clearml_logger:
                clearml_logger.report_scalar(
                    title="Final_Test_MAE",
                    series=f"Task_{task_id}",
                    value=final_perf['mae'],
                    iteration=0
                )
                clearml_logger.report_scalar(
                    title="Final_Test_RMSE",
                    series=f"Task_{task_id}",
                    value=final_perf['rmse'],
                    iteration=0
                )
    forgetting_vals = [
        {
            'mae': best_perf_each_task[t]['mae'] - final_perf_each_task[t]['mae'],
            'rmse': best_perf_each_task[t]['rmse'] - final_perf_each_task[t]['rmse']
        }
        for t in range(len(tasks_train))
    ]
    avg_final_mae = np.mean([perf['mae'] for perf in final_perf_each_task])
    avg_final_rmse = np.mean([perf['rmse'] for perf in final_perf_each_task])
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_perf_each_task': final_perf_each_task,
        'best_perf_each_task': best_perf_each_task,
        'forgetting_vals': forgetting_vals,
        'avg_final_mae': avg_final_mae,
        'avg_final_rmse': avg_final_rmse
    }, 'checkpoints/ewc_dsbn/final_model.pth')
    print("\n保存最终模型到 checkpoints/ewc_dsbn/final_model.pth")
    if clearml_logger:
        clearml_logger.report_scalar(
            title="Overall_Performance",
            series="Avg_MAE",
            value=avg_final_mae,
            iteration=0
        )
        clearml_logger.report_scalar(
            title="Overall_Performance",
            series="Avg_RMSE",
            value=avg_final_rmse,
            iteration=0
        )
        for t in range(len(tasks_train)):
            clearml_logger.report_scalar(
                title="Forgetting",
                series=f"Task_{t}_MAE",
                value=forgetting_vals[t]['mae'],
                iteration=0
            )
            clearml_logger.report_scalar(
                title="Forgetting",
                series=f"Task_{t}_RMSE",
                value=forgetting_vals[t]['rmse'],
                iteration=0
            )
    return {
        'final_perf_each_task': final_perf_each_task,
        'best_perf_each_task': best_perf_each_task,
        'forgetting_vals': forgetting_vals,
        'avg_final_mae': avg_final_mae,
        'avg_final_rmse': avg_final_rmse
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, default="fog,snow,stadium,street", 
                        help="Comma-separated list of datasets to use")
    parser.add_argument("--model_type", type=str, default="final", 
                        choices=["mem", "final"], help="Model type")
    parser.add_argument("--epochs_per_task", type=int, default=5, 
                        help="每个Task的训练Epoch数")
    parser.add_argument("--lr", type=float, default=1e-4, 
                        help="Learning rate")
    parser.add_argument("--kd_lambda", type=float, default=5.0,
                        help="Knowledge distillation loss weight")
    parser.add_argument("--ewc_lambda", type=float, default=15.0,
                        help="EWC regularization loss weight")
    parser.add_argument("--config", type=str, default="configs/jhu_domains_cl_config.yml", 
                        help="Config file path")
    parser.add_argument("--clearml_project", type=str, default="MPCount",
                        help="ClearML project name")
    parser.add_argument("--clearml_task", type=str, default="JHU_DSBN_EWC_KD", 
                        help="ClearML task name with Knowledge Distillation")
    parser.add_argument("--use_clearml", action="store_true",
                        help="Whether to use ClearML for experiment tracking")
    parser.add_argument("--safe_mode", action="store_true",
                        help="启用安全模式，使用较小的批处理大小和更保守的内存设置")
    args = parser.parse_args()
    def load_config(config_path):
        with open(config_path, 'r') as f:
            cfg = yaml.load(f, Loader=yaml.FullLoader)
        return cfg
    cfg = load_config(args.config)
    args.epochs_per_task = cfg.get('num_epochs', args.epochs_per_task) // len(cfg['train_dataset'])
    if args.safe_mode:
        print("启用安全模式，降低批处理大小")
        if 'train_loader' in cfg and 'batch_size' in cfg['train_loader']:
            cfg['train_loader']['batch_size'] = min(4, cfg['train_loader']['batch_size'])
        if 'val_loader' in cfg and 'batch_size' in cfg['val_loader']:
            cfg['val_loader']['batch_size'] = 1 
        if 'test_loader' in cfg and 'batch_size' in cfg['test_loader']:
            cfg['test_loader']['batch_size'] = 1
        if 'train_loader' in cfg:
            cfg['train_loader']['pin_memory'] = False
        if 'val_loader' in cfg:
            cfg['val_loader']['pin_memory'] = False
        if 'test_loader' in cfg:
            cfg['test_loader']['pin_memory'] = False
        if 'train_loader' in cfg and 'num_workers' in cfg['train_loader']:
            cfg['train_loader']['num_workers'] = min(1, cfg['train_loader']['num_workers'])
        if 'val_loader' in cfg and 'num_workers' in cfg['val_loader']:
            cfg['val_loader']['num_workers'] = min(1, cfg['val_loader']['num_workers'])
        if 'test_loader' in cfg and 'num_workers' in cfg['test_loader']:
            cfg['test_loader']['num_workers'] = min(1, cfg['test_loader']['num_workers'])
    task_name=join(args.clearml_task, args.model_type, args.datasets.replace(',', '_'))
    clearml_logger = CustomClearML(args.clearml_project, task_name) if args.use_clearml else None
    device = torch.device("cuda")
    print(vars(args))
    print("Using device:", device)
    master_seed = 1000
    ewc_kd_train_and_evaluate_trial(cfg, args, device, master_seed)

if __name__ == "__main__":
    main()