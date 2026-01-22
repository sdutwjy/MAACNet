import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from einops import rearrange
from math import sqrt

class DomainSpecificBatchNorm2d(nn.Module):
    """域专属批量归一化层"""
    def __init__(self, num_features, num_domains, eps=1e-5, momentum=0.1, affine=True):
        super(DomainSpecificBatchNorm2d, self).__init__()
        self.num_features = num_features
        self.num_domains = num_domains
        self.eps = eps
        self.momentum = momentum
        self.affine = affine
        
        # 为每个域创建独立的BN参数
        if self.affine:
            self.weight = nn.Parameter(torch.ones(num_domains, num_features))
            self.bias = nn.Parameter(torch.zeros(num_domains, num_features))
        else:
            self.register_parameter('weight', None)
            self.register_parameter('bias', None)
            
        # 为每个域创建独立的running统计量
        self.register_buffer('running_mean', torch.zeros(num_domains, num_features))
        self.register_buffer('running_var', torch.ones(num_domains, num_features))
        self.register_buffer('num_batches_tracked', torch.zeros(num_domains, dtype=torch.long))
        
        self.current_domain = 0  # 默认域
        
    def set_domain(self, domain_id):
        """设置当前域"""
        self.current_domain = domain_id
        
    def forward(self, x, domain_id=None):
        """前向传播
        Args:
            x: 输入特征 (B, C, H, W)
            domain_id: 域ID，如果为None则使用self.current_domain
        """
        if domain_id is None:
            domain_id = self.current_domain
            
        if domain_id >= self.num_domains:
            raise ValueError(f"Domain ID {domain_id} exceeds maximum domains {self.num_domains}")
            
        # 获取当前域的参数和统计量
        running_mean = self.running_mean[domain_id]
        running_var = self.running_var[domain_id]
        weight = self.weight[domain_id] if self.affine else None
        bias = self.bias[domain_id] if self.affine else None
        
        # 如果在训练模式，更新当前域的统计量
        if self.training:
            # 计算当前batch的统计量
            batch_mean = x.mean([0, 2, 3])
            batch_var = x.var([0, 2, 3], unbiased=False)
            
            # 更新运行统计量
            with torch.no_grad():
                if self.num_batches_tracked[domain_id] == 0:
                    # 第一次见到这个域，直接使用batch统计量
                    self.running_mean[domain_id] = batch_mean
                    self.running_var[domain_id] = batch_var
                else:
                    # 使用动量更新
                    self.running_mean[domain_id] = (1 - self.momentum) * running_mean + self.momentum * batch_mean
                    self.running_var[domain_id] = (1 - self.momentum) * running_var + self.momentum * batch_var
                self.num_batches_tracked[domain_id] += 1
            
            # 使用batch统计量进行归一化
            mean = batch_mean
            var = batch_var
        else:
            # 测试模式使用运行统计量
            mean = running_mean
            var = running_var
            
        # 执行批量归一化
        x_norm = (x - mean.view(1, -1, 1, 1)) / torch.sqrt(var.view(1, -1, 1, 1) + self.eps)
        
        if self.affine:
            x_norm = x_norm * weight.view(1, -1, 1, 1) + bias.view(1, -1, 1, 1)
            
        return x_norm
        
    def extra_repr(self):
        return f'{self.num_features}, num_domains={self.num_domains}, eps={self.eps}, momentum={self.momentum}, affine={self.affine}'

class DomainAdapter(nn.Module):
    """域专属适配器 - 轻量级瓶颈残差结构"""
    def __init__(self, in_features, num_domains, reduction_ratio=16, gate_init=0.1):
        super(DomainAdapter, self).__init__()
        self.in_features = in_features
        self.num_domains = num_domains
        self.reduction_ratio = reduction_ratio
        self.hidden_features = max(in_features // reduction_ratio, 8)  # 确保最小维度
        
        # 为每个域创建独立的适配器网络
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_features, self.hidden_features, 1, bias=False),  # 降维
                nn.ReLU(inplace=True),
                nn.Conv2d(self.hidden_features, in_features, 1, bias=False),  # 升维
            ) for _ in range(num_domains)
        ])
        
        # 可学习的门控参数，控制适配器输出的注入强度
        self.gates = nn.Parameter(torch.full((num_domains, in_features), gate_init))
        
        # 初始化适配器权重为接近零，确保初始时几乎不影响主干
        for adapter in self.adapters:
            for module in adapter.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.zeros_(module.weight)
        
        self.current_domain = 0
        
    def set_domain(self, domain_id):
        """设置当前域"""
        self.current_domain = domain_id
        
    def forward(self, x, domain_id=None):
        """前向传播
        Args:
            x: 输入特征 (B, C, H, W)
            domain_id: 域ID，如果为None则使用self.current_domain
        Returns:
            adapted_x: 主干特征 + 域适配特征
        """
        if domain_id is None:
            domain_id = self.current_domain
            
        if domain_id >= self.num_domains:
            raise ValueError(f"Domain ID {domain_id} exceeds maximum domains {self.num_domains}")
            
        # 通过对应域的适配器
        adapter_output = self.adapters[domain_id](x)
        
        # 应用门控
        gate = self.gates[domain_id].view(1, -1, 1, 1)  # (1, C, 1, 1)
        gated_output = adapter_output * gate
        
        # 残差连接
        adapted_x = x + gated_output
        
        return adapted_x
        
    def extra_repr(self):
        return f'in_features={self.in_features}, num_domains={self.num_domains}, reduction_ratio={self.reduction_ratio}'

class AdapterMixin:
    """域适配器混合类，为模型添加适配器支持"""
    def __init__(self, num_domains=1, use_adapter=False, adapter_reduction_ratio=16):
        self.num_domains = num_domains
        self.use_adapter = use_adapter
        self.adapter_reduction_ratio = adapter_reduction_ratio
        self.current_domain = 0
        
    def set_domain(self, domain_id):
        """设置模型的当前域（包括DSBN和适配器）"""
        self.current_domain = domain_id
        # 递归设置所有适配器和DSBN层的域
        self._set_domain_recursive(self, domain_id)
        
    def _set_domain_recursive(self, module, domain_id):
        """递归设置所有子模块的域"""
        for child in module.children():
            if hasattr(child, 'set_domain'):
                child.set_domain(domain_id)
            elif hasattr(child, 'bn') and hasattr(child.bn, 'set_domain'):
                child.bn.set_domain(domain_id)
            elif hasattr(child, 'adapter') and hasattr(child.adapter, 'set_domain'):
                child.adapter.set_domain(domain_id)
            else:
                self._set_domain_recursive(child, domain_id)

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False, bn=False, relu=True, num_domains=1, use_dsbn=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, bias=bias)
        self.use_dsbn = use_dsbn
        
        if bn:
            if use_dsbn and num_domains > 1:
                self.bn = DomainSpecificBatchNorm2d(out_channels, num_domains)
            else:
                self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.bn = None
            
        self.relu = nn.ReLU(inplace=True) if relu else None

    def forward(self, x, domain_id=None):
        y = self.conv(x)
        if self.bn is not None:
            if self.use_dsbn and hasattr(self.bn, 'set_domain'):
                y = self.bn(y, domain_id)
            else:
                y = self.bn(y)
        if self.relu is not None:
            y = self.relu(y)
        return y

def upsample(x, scale_factor=2, mode='bilinear'):
    if mode == 'nearest':
        return F.interpolate(x, scale_factor=scale_factor, mode=mode)
    else:
        return F.interpolate(x, scale_factor=scale_factor, mode=mode, align_corners=False)
    
class DSBNMixin:
    """域专属BatchNorm混合类，为模型添加域支持"""
    def __init__(self, num_domains=1, use_dsbn=False):
        self.num_domains = num_domains
        self.use_dsbn = use_dsbn
        self.current_domain = 0
        
    def set_domain(self, domain_id):
        """设置模型的当前域"""
        self.current_domain = domain_id
        # 递归设置所有DSBN层的域
        self._set_domain_recursive(self, domain_id)
        
    def _set_domain_recursive(self, module, domain_id):
        """递归设置所有子模块的域"""
        for child in module.children():
            if hasattr(child, 'set_domain'):
                child.set_domain(domain_id)
            elif hasattr(child, 'bn') and hasattr(child.bn, 'set_domain'):
                child.bn.set_domain(domain_id)
            else:
                self._set_domain_recursive(child, domain_id)

class DGModel_base(nn.Module, DSBNMixin):
    def __init__(self, pretrained=True, den_dropout=0.5, num_domains=1, use_dsbn=False):
        nn.Module.__init__(self)
        DSBNMixin.__init__(self, num_domains, use_dsbn)

        self.den_dropout = den_dropout

        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT if pretrained else None)
        self.enc1 = nn.Sequential(*list(vgg.features.children())[:23])
        self.enc2 = nn.Sequential(*list(vgg.features.children())[23:33])
        self.enc3 = nn.Sequential(*list(vgg.features.children())[33:43])

        self.dec3 = nn.Sequential(
            ConvBlock(512, 1024, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            ConvBlock(1024, 512, bn=True, num_domains=num_domains, use_dsbn=use_dsbn)
        )

        self.dec2 = nn.Sequential(
            ConvBlock(1024, 512, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            ConvBlock(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn)
        )

        self.dec1 = nn.Sequential(
            ConvBlock(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            ConvBlock(256, 128, bn=True, num_domains=num_domains, use_dsbn=use_dsbn)
        )

        self.den_dec = nn.Sequential(
            ConvBlock(512+256+128, 256, kernel_size=1, padding=0, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            nn.Dropout2d(p=den_dropout)
        )

        self.den_head = nn.Sequential(
            ConvBlock(256, 1, kernel_size=1, padding=0)
        )

    def _forward_block_with_domain(self, block, x, domain_id=None):
        """辅助函数：通过块传递输入，并传递域信息"""
        if domain_id is None:
            domain_id = self.current_domain
            
        if isinstance(block, nn.Sequential):
            for layer in block:
                if hasattr(layer, 'forward') and 'domain_id' in layer.forward.__code__.co_varnames:
                    x = layer(x, domain_id)
                else:
                    x = layer(x)
        else:
            if hasattr(block, 'forward') and 'domain_id' in block.forward.__code__.co_varnames:
                x = block(x, domain_id)
            else:
                x = block(x)
        return x

    def forward_fe(self, x, domain_id=None):
        if domain_id is None:
            domain_id = self.current_domain
            
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        x = self._forward_block_with_domain(self.dec3, x3, domain_id)
        y3 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x2], dim=1)

        x = self._forward_block_with_domain(self.dec2, x, domain_id)
        y2 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x1], dim=1)

        x = self._forward_block_with_domain(self.dec1, x, domain_id)
        y1 = x

        y2 = upsample(y2, scale_factor=2)
        y3 = upsample(y3, scale_factor=4)

        y_cat = torch.cat([y1, y2, y3], dim=1)

        return y_cat, x3
    
    def forward(self, x, domain_id=None):
        y_cat, _ = self.forward_fe(x, domain_id)

        y_den = self._forward_block_with_domain(self.den_dec, y_cat, domain_id)
        d = self._forward_block_with_domain(self.den_head, y_den, domain_id)
        d = upsample(d, scale_factor=4)

        return d
    
class DGModel_mem(DGModel_base):
    def __init__(self, pretrained=True, mem_size=1024, mem_dim=256, den_dropout=0.5, num_domains=1, use_dsbn=False):
        super().__init__(pretrained, den_dropout, num_domains, use_dsbn)

        self.mem_size = mem_size
        self.mem_dim = mem_dim

        self.mem = nn.Parameter(torch.FloatTensor(1, self.mem_dim, self.mem_size).normal_(0.0, 1.0))

        self.den_dec = nn.Sequential(
            ConvBlock(512+256+128, self.mem_dim, kernel_size=1, padding=0, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            nn.Dropout2d(p=den_dropout)
        )

        self.den_head = nn.Sequential(
            ConvBlock(self.mem_dim, 1, kernel_size=1, padding=0)
        )

    def forward_mem(self, y):
        b, k, h, w = y.shape
        m = self.mem.repeat(b, 1, 1)
        m_key = m.transpose(1, 2)
        y_ = y.view(b, k, -1)
        logits = torch.bmm(m_key, y_) / sqrt(k)
        y_new = torch.bmm(m_key.transpose(1, 2), F.softmax(logits, dim=1))
        y_new_ = y_new.view(b, k, h, w)

        return y_new_, logits
    
    def forward(self, x, domain_id=None):
        y_cat, _ = self.forward_fe(x, domain_id)

        y_den = self._forward_block_with_domain(self.den_dec, y_cat, domain_id)
        y_den_new, _ = self.forward_mem(y_den)
        d = self._forward_block_with_domain(self.den_head, y_den_new, domain_id)

        d = upsample(d, scale_factor=4)

        return d
    
class DGModel_memadd(DGModel_mem):
    def __init__(self, pretrained=True, mem_size=1024, mem_dim=256, den_dropout=0.5, err_thrs=0.5):
        super().__init__(pretrained, mem_size, mem_dim, den_dropout)

        self.err_thrs = err_thrs

        self.den_dec = nn.Sequential(
            ConvBlock(512+256+128, 256, kernel_size=1, padding=0, bn=True)
        )

    def jsd(self, logits1, logits2):
        p1 = F.softmax(logits1, dim=1)
        p2 = F.softmax(logits2, dim=1)
        # pm = (0.5 * (p1 + p2))
        # jsd = 0.5 / logits1.shape[2] * (F.kl_div(p1.log(), pm, reduction='batchmean') + \
        #           F.kl_div(p2.log(), pm, reduction='batchmean'))
        # log_p1 = F.log_softmax(logits1, dim=1)
        # log_p2 = F.log_softmax(logits2, dim=1)
        # jsd = F.kl_div(log_p2, log_p1, reduction='batchmean', log_target=True) / logits1.shape[2]
        jsd = F.mse_loss(p1, p2)
        return jsd

    def forward_train(self, img1, img2):
        y_cat1, _ = self.forward_fe(img1)
        y_cat2, _ = self.forward_fe(img2)
        y_den1 = self.den_dec(y_cat1)
        y_den2 = self.den_dec(y_cat2)
        y_in1 = F.instance_norm(y_den1, eps=1e-5)
        y_in2 = F.instance_norm(y_den2, eps=1e-5)

        e_y = torch.abs(y_in1 - y_in2)
        e_mask = (e_y < self.err_thrs).clone().detach()

        y_den_masked1 = F.dropout2d(y_den1 * e_mask, self.den_dropout)
        y_den_masked2 = F.dropout2d(y_den2 * e_mask, self.den_dropout)

        y_den_new1, logits1 = self.forward_mem(y_den_masked1)
        y_den_new2, logits2 = self.forward_mem(y_den_masked2)
        loss_con = self.jsd(logits1, logits2)

        d1 = self.den_head(y_den_new1)
        d2 = self.den_head(y_den_new2)

        d1 = upsample(d1, scale_factor=4)
        d2 = upsample(d2, scale_factor=4)

        return d1, d2, loss_con
    
class DGModel_cls(DGModel_base):
    def __init__(self, pretrained=True, den_dropout=0.5, cls_dropout=0.5, cls_thrs=0.5):
        super().__init__(pretrained, den_dropout)

        self.cls_dropout = cls_dropout
        self.cls_thrs = cls_thrs

        self.cls_head = nn.Sequential(
            ConvBlock(512, 256, bn=True),
            nn.Dropout2d(p=self.cls_dropout),
            ConvBlock(256, 1, kernel_size=1, padding=0, relu=False),
            nn.Sigmoid()
        )

    def transform_cls_map_gt(self, c_gt):
        return upsample(c_gt, scale_factor=4, mode='nearest')
    
    def transform_cls_map_pred(self, c):
        c_new = c.clone().detach()
        c_new[c<self.cls_thrs] = 0
        c_new[c>=self.cls_thrs] = 1
        c_resized = upsample(c_new, scale_factor=4, mode='nearest')

        return c_resized

    def transform_cls_map(self, c, c_gt=None):
        if c_gt is not None:
            return self.transform_cls_map_gt(c_gt)
        else:
            return self.transform_cls_map_pred(c)
    
    def forward(self, x, c_gt=None):
        y_cat, x3 = self.forward_fe(x)

        y_den = self.den_dec(y_cat)

        c = self.cls_head(x3)
        c_resized = self.transform_cls_map(c, c_gt)
        d = self.den_head(y_den)
        dc = d * c_resized
        dc = upsample(dc, scale_factor=4)

        return dc, c
    
class DGModel_memcls(DGModel_mem):
    def __init__(self, pretrained=True, mem_size=1024, mem_dim=256, den_dropout=0.5, cls_dropout=0.5, cls_thrs=0.5, num_domains=1, use_dsbn=False):
        super().__init__(pretrained, mem_size, mem_dim, den_dropout, num_domains, use_dsbn)

        self.cls_dropout = cls_dropout
        self.cls_thrs = cls_thrs

        self.cls_head = nn.Sequential(
            ConvBlock(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn),
            nn.Dropout2d(p=self.cls_dropout),
            ConvBlock(256, 1, kernel_size=1, padding=0, relu=False),
            nn.Sigmoid()
        )

    def transform_cls_map_gt(self, c_gt):
        return upsample(c_gt, scale_factor=4, mode='nearest')
    
    def transform_cls_map_pred(self, c):
        c_new = c.clone().detach()
        c_new[c<self.cls_thrs] = 0
        c_new[c>=self.cls_thrs] = 1
        c_resized = upsample(c_new, scale_factor=4, mode='nearest')

        return c_resized

    def transform_cls_map(self, c, c_gt=None):
        if c_gt is not None:
            return self.transform_cls_map_gt(c_gt)
        else:
            return self.transform_cls_map_pred(c)
    
    def forward(self, x, c_gt=None):
        y_cat, x3 = self.forward_fe(x)

        y_den = self.den_dec(y_cat)
        y_den_new, _ = self.forward_mem(y_den)

        c = self.cls_head(x3)
        c_resized = self.transform_cls_map(c, c_gt)
        d = self.den_head(y_den_new)
        dc = d * c_resized
        dc = upsample(dc, scale_factor=4)

        return dc, c
    
class DGModel_final(DGModel_memcls):
    def __init__(self, pretrained=True, mem_size=1024, mem_dim=256, cls_thrs=0.5, err_thrs=0.5, den_dropout=0.5, cls_dropout=0.5, has_err_loss=False, num_domains=1, use_dsbn=False):
        super().__init__(pretrained, mem_size, mem_dim, den_dropout, cls_dropout, cls_thrs, num_domains, use_dsbn)

        self.err_thrs = err_thrs
        self.has_err_loss = has_err_loss

        self.den_dec = nn.Sequential(
            ConvBlock(512+256+128, self.mem_dim, kernel_size=1, padding=0, bn=True, num_domains=num_domains, use_dsbn=use_dsbn)
        )
    
    def jsd(self, logits1, logits2):
        p1 = F.softmax(logits1, dim=1)
        p2 = F.softmax(logits2, dim=1)
        # pm = (0.5 * (p1 + p2))
        # jsd = 0.5 / logits1.shape[2] * (F.kl_div(p1.log(), pm, reduction='batchmean') + \
        #           F.kl_div(p2.log(), pm, reduction='batchmean'))
        # log_p1 = F.log_softmax(logits1, dim=1)
        # log_p2 = F.log_softmax(logits2, dim=1)
        # jsd = F.kl_div(log_p2, log_p1, reduction='batchmean', log_target=True) / logits1.shape[2]
        jsd = F.mse_loss(p1, p2)
        return jsd
    
    def forward_train(self, img1, img2, c_gt=None):
        y_cat1, x3_1 = self.forward_fe(img1)
        y_cat2, x3_2 = self.forward_fe(img2)
        y_den1 = self.den_dec(y_cat1)
        y_den2 = self.den_dec(y_cat2)
        y_in1 = F.instance_norm(y_den1, eps=1e-5)
        y_in2 = F.instance_norm(y_den2, eps=1e-5)

        e_y = torch.abs(y_in1 - y_in2)
        e_mask = (e_y < self.err_thrs).clone().detach()
        # e_y = torch.square(y_in1 - y_in2)
        # e_mask = ((e_y).mean(dim=1, keepdim=True) < self.err_thrs).clone().detach()
        # print(e_mask.sum() / e_mask.numel())
        loss_err = F.l1_loss(y_in1, y_in2) if self.has_err_loss else 0

        y_den_masked1 = F.dropout2d(y_den1 * e_mask, self.den_dropout)
        y_den_masked2 = F.dropout2d(y_den2 * e_mask, self.den_dropout)

        y_den_new1, logits1 = self.forward_mem(y_den_masked1)
        y_den_new2, logits2 = self.forward_mem(y_den_masked2)
        loss_con = self.jsd(logits1, logits2)

        c1 = self.cls_head(x3_1)
        c2 = self.cls_head(x3_2)

        c_resized_gt = self.transform_cls_map_gt(c_gt)
        c_resized1 = self.transform_cls_map_pred(c1)
        c_resized2 = self.transform_cls_map_pred(c2)
        c_err = torch.abs(c_resized1 - c_resized2)
        c_resized = torch.clamp(c_resized_gt + c_err, 0, 1)

        d1 = self.den_head(y_den_new1)
        d2 = self.den_head(y_den_new2)
        dc1 = upsample(d1 * c_resized, scale_factor=4)
        dc2 = upsample(d2 * c_resized, scale_factor=4)
        c_err = upsample(c_err, scale_factor=4)

        return dc1, dc2, c1, c2, c_err, loss_con, loss_err

# ================= 支持适配器的模型变体 =================

class ConvBlockWithAdapter(nn.Module):
    """支持域适配器的卷积块"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, bias=False, 
                 bn=False, relu=True, num_domains=1, use_dsbn=False, use_adapter=False, adapter_reduction_ratio=16):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation=dilation, bias=bias)
        self.use_dsbn = use_dsbn
        self.use_adapter = use_adapter
        
        if bn:
            if use_dsbn and num_domains > 1:
                self.bn = DomainSpecificBatchNorm2d(out_channels, num_domains)
            else:
                self.bn = nn.BatchNorm2d(out_channels)
        else:
            self.bn = None
            
        self.relu = nn.ReLU(inplace=True) if relu else None
        
        # 添加域适配器
        if use_adapter and num_domains > 1:
            self.adapter = DomainAdapter(out_channels, num_domains, adapter_reduction_ratio)
        else:
            self.adapter = None

    def forward(self, x, domain_id=None):
        y = self.conv(x)
        
        # BatchNorm
        if self.bn is not None:
            if self.use_dsbn and hasattr(self.bn, 'set_domain'):
                y = self.bn(y, domain_id)
            else:
                y = self.bn(y)
        
        # ReLU
        if self.relu is not None:
            y = self.relu(y)
            
        # 域适配器
        if self.adapter is not None:
            y = self.adapter(y, domain_id)
            
        return y

class DGModel_base_ada(nn.Module, DSBNMixin, AdapterMixin):
    """支持DSBN和域适配器的基础模型"""
    def __init__(self, pretrained=True, den_dropout=0.5, num_domains=1, use_dsbn=False, 
                 use_adapter=False, adapter_reduction_ratio=16, adapter_layers=None):
        nn.Module.__init__(self)
        DSBNMixin.__init__(self, num_domains, use_dsbn)
        AdapterMixin.__init__(self, num_domains, use_adapter, adapter_reduction_ratio)

        self.den_dropout = den_dropout
        self.adapter_layers = adapter_layers or ['dec3', 'dec2', 'dec1']  # 默认在decoder层添加适配器

        vgg = models.vgg16_bn(weights=models.VGG16_BN_Weights.DEFAULT if pretrained else None)
        self.enc1 = nn.Sequential(*list(vgg.features.children())[:23])
        self.enc2 = nn.Sequential(*list(vgg.features.children())[23:33])
        self.enc3 = nn.Sequential(*list(vgg.features.children())[33:43])

        # 在指定层使用适配器
        use_adapter_dec3 = 'dec3' in self.adapter_layers
        use_adapter_dec2 = 'dec2' in self.adapter_layers  
        use_adapter_dec1 = 'dec1' in self.adapter_layers
        use_adapter_den_dec = 'den_dec' in self.adapter_layers

        self.dec3 = nn.Sequential(
            ConvBlockWithAdapter(512, 1024, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec3, adapter_reduction_ratio=adapter_reduction_ratio),
            ConvBlockWithAdapter(1024, 512, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec3, adapter_reduction_ratio=adapter_reduction_ratio)
        )

        self.dec2 = nn.Sequential(
            ConvBlockWithAdapter(1024, 512, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec2, adapter_reduction_ratio=adapter_reduction_ratio),
            ConvBlockWithAdapter(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec2, adapter_reduction_ratio=adapter_reduction_ratio)
        )

        self.dec1 = nn.Sequential(
            ConvBlockWithAdapter(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec1, adapter_reduction_ratio=adapter_reduction_ratio),
            ConvBlockWithAdapter(256, 128, bn=True, num_domains=num_domains, use_dsbn=use_dsbn, 
                               use_adapter=use_adapter_dec1, adapter_reduction_ratio=adapter_reduction_ratio)
        )

        self.den_dec = nn.Sequential(
            ConvBlockWithAdapter(512+256+128, 256, kernel_size=1, padding=0, bn=True, num_domains=num_domains, 
                               use_dsbn=use_dsbn, use_adapter=use_adapter_den_dec, adapter_reduction_ratio=adapter_reduction_ratio),
            nn.Dropout2d(p=den_dropout)
        )

        self.den_head = nn.Sequential(
            ConvBlockWithAdapter(256, 1, kernel_size=1, padding=0)
        )

    def _forward_block_with_domain(self, block, x, domain_id=None):
        """辅助函数：通过块传递输入，并传递域信息"""
        if domain_id is None:
            domain_id = self.current_domain
            
        if isinstance(block, nn.Sequential):
            for layer in block:
                if hasattr(layer, 'forward') and 'domain_id' in layer.forward.__code__.co_varnames:
                    x = layer(x, domain_id)
                else:
                    x = layer(x)
        else:
            if hasattr(block, 'forward') and 'domain_id' in block.forward.__code__.co_varnames:
                x = block(x, domain_id)
            else:
                x = block(x)
        return x

    def forward_fe(self, x, domain_id=None):
        if domain_id is None:
            domain_id = self.current_domain
            
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x3 = self.enc3(x2)

        x = self._forward_block_with_domain(self.dec3, x3, domain_id)
        y3 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x2], dim=1)

        x = self._forward_block_with_domain(self.dec2, x, domain_id)
        y2 = x
        x = upsample(x, scale_factor=2)
        x = torch.cat([x, x1], dim=1)

        x = self._forward_block_with_domain(self.dec1, x, domain_id)
        y1 = x

        y2 = upsample(y2, scale_factor=2)
        y3 = upsample(y3, scale_factor=4)

        y_cat = torch.cat([y1, y2, y3], dim=1)

        return y_cat, x3
    
    def forward(self, x, domain_id=None):
        y_cat, _ = self.forward_fe(x, domain_id)

        y_den = self._forward_block_with_domain(self.den_dec, y_cat, domain_id)
        d = self._forward_block_with_domain(self.den_head, y_den, domain_id)
        d = upsample(d, scale_factor=4)

        return d

class DGModel_final_ada(DGModel_base_ada):
    """支持DSBN和域适配器的最终模型"""
    def __init__(self, pretrained=True, mem_size=1024, mem_dim=256, cls_thrs=0.5, err_thrs=0.5, 
                 den_dropout=0.5, cls_dropout=0.5, has_err_loss=False, num_domains=1, use_dsbn=False,
                 use_adapter=False, adapter_reduction_ratio=16, adapter_layers=None):
        super().__init__(pretrained, den_dropout, num_domains, use_dsbn, use_adapter, adapter_reduction_ratio, adapter_layers)
        
        self.mem_size = mem_size
        self.mem_dim = mem_dim
        self.cls_thrs = cls_thrs
        self.err_thrs = err_thrs
        self.has_err_loss = has_err_loss
        self.cls_dropout = cls_dropout

        self.mem = nn.Parameter(torch.FloatTensor(1, self.mem_dim, self.mem_size).normal_(0.0, 1.0))

        # 更新den_dec和cls_head
        use_adapter_den_dec = 'den_dec' in self.adapter_layers
        use_adapter_cls = 'cls_head' in self.adapter_layers
        
        self.den_dec = nn.Sequential(
            ConvBlockWithAdapter(512+256+128, self.mem_dim, kernel_size=1, padding=0, bn=True, 
                               num_domains=num_domains, use_dsbn=use_dsbn, use_adapter=use_adapter_den_dec, 
                               adapter_reduction_ratio=adapter_reduction_ratio)
        )

        self.cls_head = nn.Sequential(
            ConvBlockWithAdapter(512, 256, bn=True, num_domains=num_domains, use_dsbn=use_dsbn,
                               use_adapter=use_adapter_cls, adapter_reduction_ratio=adapter_reduction_ratio),
            nn.Dropout2d(p=self.cls_dropout),
            ConvBlockWithAdapter(256, 1, kernel_size=1, padding=0, relu=False),
            nn.Sigmoid()
        )
        
        self.den_head = nn.Sequential(
            ConvBlockWithAdapter(self.mem_dim, 1, kernel_size=1, padding=0)
        )

    def forward_mem(self, y):
        b, k, h, w = y.shape
        m = self.mem.repeat(b, 1, 1)
        m_key = m.transpose(1, 2)
        y_ = y.view(b, k, -1)
        logits = torch.bmm(m_key, y_) / sqrt(k)
        y_new = torch.bmm(m_key.transpose(1, 2), F.softmax(logits, dim=1))
        y_new_ = y_new.view(b, k, h, w)
        return y_new_, logits

    def jsd(self, logits1, logits2):
        p1 = F.softmax(logits1, dim=1)
        p2 = F.softmax(logits2, dim=1)
        jsd = F.mse_loss(p1, p2)
        return jsd
    
    def transform_cls_map_gt(self, c_gt):
        return upsample(c_gt, scale_factor=4, mode='nearest')
    
    def transform_cls_map_pred(self, c):
        c_new = c.clone().detach()
        c_new[c<self.cls_thrs] = 0
        c_new[c>=self.cls_thrs] = 1
        c_resized = upsample(c_new, scale_factor=4, mode='nearest')
        return c_resized

    def transform_cls_map(self, c, c_gt=None):
        if c_gt is not None:
            return self.transform_cls_map_gt(c_gt)
        else:
            return self.transform_cls_map_pred(c)
    
    def forward_train(self, img1, img2, c_gt=None, domain_id=None):
        y_cat1, x3_1 = self.forward_fe(img1, domain_id)
        y_cat2, x3_2 = self.forward_fe(img2, domain_id)
        y_den1 = self._forward_block_with_domain(self.den_dec, y_cat1, domain_id)
        y_den2 = self._forward_block_with_domain(self.den_dec, y_cat2, domain_id)
        y_in1 = F.instance_norm(y_den1, eps=1e-5)
        y_in2 = F.instance_norm(y_den2, eps=1e-5)

        e_y = torch.abs(y_in1 - y_in2)
        e_mask = (e_y < self.err_thrs).clone().detach()
        loss_err = F.l1_loss(y_in1, y_in2) if self.has_err_loss else 0

        y_den_masked1 = F.dropout2d(y_den1 * e_mask, self.den_dropout)
        y_den_masked2 = F.dropout2d(y_den2 * e_mask, self.den_dropout)

        y_den_new1, logits1 = self.forward_mem(y_den_masked1)
        y_den_new2, logits2 = self.forward_mem(y_den_masked2)
        loss_con = self.jsd(logits1, logits2)

        c1 = self._forward_block_with_domain(self.cls_head, x3_1, domain_id)
        c2 = self._forward_block_with_domain(self.cls_head, x3_2, domain_id)

        c_resized_gt = self.transform_cls_map_gt(c_gt)
        c_resized1 = self.transform_cls_map_pred(c1)
        c_resized2 = self.transform_cls_map_pred(c2)
        c_err = torch.abs(c_resized1 - c_resized2)
        c_resized = torch.clamp(c_resized_gt + c_err, 0, 1)

        d1 = self._forward_block_with_domain(self.den_head, y_den_new1, domain_id)
        d2 = self._forward_block_with_domain(self.den_head, y_den_new2, domain_id)
        dc1 = upsample(d1 * c_resized, scale_factor=4)
        dc2 = upsample(d2 * c_resized, scale_factor=4)
        c_err = upsample(c_err, scale_factor=4)

        return dc1, dc2, c1, c2, c_err, loss_con, loss_err
        
    def forward(self, x, domain_id=None):
        y_cat, x3 = self.forward_fe(x, domain_id)
        y_den = self._forward_block_with_domain(self.den_dec, y_cat, domain_id)
        y_den_new, _ = self.forward_mem(y_den)
        c = self._forward_block_with_domain(self.cls_head, x3, domain_id)
        c_resized = self.transform_cls_map_pred(c)
        d = self._forward_block_with_domain(self.den_head, y_den_new, domain_id)
        dc = d * c_resized
        dc = upsample(dc, scale_factor=4)
        return dc, c