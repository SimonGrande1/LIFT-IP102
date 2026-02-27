#!/usr/bin/env python3
"""
计算 LIFT-plus 模型的训练参数量和 FLOPs
"""
import os
import sys
import torch
import torch.nn as nn
from utils.config import _C as cfg
from trainer import Trainer

try:
    from thop import profile, clever_format
    HAS_THOP = True
except ImportError:
    print("Warning: thop not installed. Install with: pip install thop")
    HAS_THOP = False

try:
    from fvcore.nn import FlopCountMode, flop_count
    HAS_FVCORE = True
except ImportError:
    print("Warning: fvcore not installed. Install with: pip install fvcore")
    HAS_FVCORE = False


def count_trainable_parameters(model):
    """计算训练参数量"""
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params


def count_tuner_parameters(tuner):
    """计算tuner中的参数量（实际训练的参数）"""
    tuner_params = sum(p.numel() for p in tuner.parameters())
    return tuner_params


def format_number(num):
    """格式化数字显示"""
    if num >= 1e9:
        return f"{num / 1e9:.2f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.2f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.2f}K"
    else:
        return str(num)


class ModelWrapper(nn.Module):
    """包装模型以便thop计算FLOPs"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, image, text):
        return self.model(image=image, text=text, is_text_feature=False)


def calculate_flops_thop(model, input_shape=(1, 3, 224, 224), num_classes=102, tuner_only=False):
    """使用 thop 计算 FLOPs
    
    Args:
        model: 完整模型
        input_shape: 输入图像形状
        num_classes: 类别数
        tuner_only: 如果True，只计算tuner部分的FLOPs（需要创建baseline模型对比）
    """
    if not HAS_THOP:
        return None
    
    from clip import clip
    
    model.eval()
    device = next(model.parameters()).device
    dummy_image = torch.randn(input_shape).to(device)
    
    # 创建dummy text prompts（所有类别）
    template = " A photo of  {}, a type of insect pest."
    dummy_classnames = [f"class_{i}" for i in range(num_classes)]
    prompts = [template.format(name) for name in dummy_classnames]
    dummy_text = clip.tokenize(prompts).to(device)
    
    if tuner_only:
        # 计算增量FLOPs：创建baseline模型（无tuner）进行对比
        # 注意：这需要重新构建模型，比较复杂
        # 更实际的方法是手动估算tuner的FLOPs
        print("  Note: Calculating tuner-only FLOPs requires baseline comparison.")
        print("  This is complex, so we'll estimate tuner FLOPs manually.")
        return None
    
    # 使用包装类
    wrapped_model = ModelWrapper(model)
    wrapped_model.eval()
    
    with torch.no_grad():
        flops, params = profile(wrapped_model, inputs=(dummy_image, dummy_text), verbose=False)
    
    return flops, params


def estimate_tuner_flops(cfg, num_classes=102, resolution=224):
    """手动估算tuner部分的增量FLOPs"""
    from clip import clip
    
    # 图像编码器参数
    image_embed_dim = 768  # ViT-B/16
    num_image_blocks = 12
    image_seq_len = (resolution // 16) ** 2 + 1  # patch数量 + cls token
    
    # 文本编码器参数
    text_embed_dim = 512
    num_text_blocks = 12
    text_seq_len = 77  # CLIP标准序列长度
    
    tuner_flops = 0
    
    # 图像编码器tuner FLOPs
    if getattr(cfg.v, 'pt', False):
        pt_layers = cfg.v.pt_layers if isinstance(cfg.v.pt_layers, list) else list(range(num_image_blocks))
        pt_len = getattr(cfg.v, 'pt_len', None) or 32
        # Prompt计算：每个prompt token需要与embed_dim做运算
        # 简化估算：prompt在attention中的计算
        for layer_idx in pt_layers:
            # Attention中prompt参与的计算
            tuner_flops += pt_len * image_embed_dim * image_seq_len * 2  # QK和attention计算
    
    if getattr(cfg.v, 'lora', False) and getattr(cfg.v, 'lora_loc', 'attn') == "mlp":
        lora_layers = cfg.v.lora_layers if isinstance(cfg.v.lora_layers, list) else list(range(num_image_blocks))
        lora_dim = getattr(cfg.v, 'lora_dim', None) or 16
        mlp_hidden_dim = image_embed_dim * 4  # 3072 for ViT-B
        for layer_idx in lora_layers:
            # LoRA FC1: seq_len * embed_dim * lora_dim
            tuner_flops += image_seq_len * image_embed_dim * lora_dim
            # LoRA FC1 up: seq_len * lora_dim * mlp_hidden_dim
            tuner_flops += image_seq_len * lora_dim * mlp_hidden_dim
            # LoRA FC2: seq_len * mlp_hidden_dim * lora_dim
            tuner_flops += image_seq_len * mlp_hidden_dim * lora_dim
            # LoRA FC2 up: seq_len * lora_dim * embed_dim
            tuner_flops += image_seq_len * lora_dim * image_embed_dim
    
    if getattr(cfg.v, 'adapter', False):
        adapter_layers = cfg.v.adapter_layers if isinstance(cfg.v.adapter_layers, list) else list(range(num_image_blocks))
        adapter_dim = getattr(cfg.v, 'adapter_dim', None) or 256
        for layer_idx in adapter_layers:
            # Adapter down: seq_len * embed_dim * adapter_dim
            tuner_flops += image_seq_len * image_embed_dim * adapter_dim
            # Adapter up: seq_len * adapter_dim * embed_dim
            tuner_flops += image_seq_len * adapter_dim * image_embed_dim
    
    # 文本编码器tuner FLOPs
    if getattr(cfg, 'coop', False):
        ctx_len = getattr(cfg, 'coop_len', None) or getattr(cfg, 'coop_ctx_len', 4)
        # Context在文本序列中的计算
        if getattr(cfg, 'coop_csc', False):
            # CSC: 每个类别都有自己的context
            tuner_flops += num_classes * ctx_len * text_embed_dim * text_seq_len
        else:
            # Unified context
            tuner_flops += ctx_len * text_embed_dim * text_seq_len
    
    if getattr(cfg.l, 'lora', False) and getattr(cfg.l, 'lora_loc', 'attn') == "mlp":
        lora_layers = cfg.l.lora_layers if isinstance(cfg.l.lora_layers, list) else list(range(num_text_blocks))
        lora_dim = getattr(cfg.l, 'lora_dim', None) or 16
        mlp_hidden_dim = text_embed_dim * 4  # 2048 for text encoder
        for layer_idx in lora_layers:
            tuner_flops += text_seq_len * text_embed_dim * lora_dim
            tuner_flops += text_seq_len * lora_dim * mlp_hidden_dim
            tuner_flops += text_seq_len * mlp_hidden_dim * lora_dim
            tuner_flops += text_seq_len * lora_dim * text_embed_dim
    
    if getattr(cfg.l, 'adapter', False):
        adapter_layers = cfg.l.adapter_layers if isinstance(cfg.l.adapter_layers, list) else list(range(num_text_blocks))
        adapter_dim = getattr(cfg.l, 'adapter_dim', None) or 256
        for layer_idx in adapter_layers:
            tuner_flops += text_seq_len * text_embed_dim * adapter_dim
            tuner_flops += text_seq_len * adapter_dim * text_embed_dim
    
    return tuner_flops


def calculate_flops_fvcore(model, input_shape=(1, 3, 224, 224)):
    """使用 fvcore 计算 FLOPs"""
    if not HAS_FVCORE:
        return None
    
    model.eval()
    dummy_input = torch.randn(input_shape).to(next(model.parameters()).device)
    
    with torch.no_grad():
        flops_dict, _ = flop_count(model, (dummy_input,), mode=FlopCountMode.TRAIN)
        total_flops = sum(flops_dict.values())
    
    return total_flops


def build_model_without_data(cfg):
    """构建模型但不加载数据（用于参数量计算）"""
    from models import PEFT_Model
    from clip import clip
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 加载backbone
    if cfg.backbone.startswith("CLIP-"):
        backbone = cfg.backbone[5:]
        print(f"Loading CLIP (backbone: {backbone})")
        model = clip.load(backbone, device=device)[0]
    else:
        raise ValueError(f"Unsupported backbone: {cfg.backbone}")
    
    # 创建PEFT模型
    peft_model = PEFT_Model(model).to(device)
    
    # 设置精度
    prec = cfg.prec_train
    if prec == "fp16":
        peft_model.half()
    elif prec in ["fp32", "amp"]:
        peft_model.float()
    
    return peft_model, device


def get_num_classes(cfg):
    """从数据集配置获取类别数"""
    # 尝试读取classnames文件
    dataset_name = cfg.dataset
    if dataset_name == "IP102":
        classnames_file = "./datasets/IP102/classnames.txt"
    else:
        # 默认值，可以根据需要扩展
        return 102
    
    if os.path.exists(classnames_file):
        with open(classnames_file, "r") as f:
            num_classes = len([line.strip() for line in f if line.strip()])
        return num_classes
    else:
        # 如果文件不存在，使用默认值
        print(f"Warning: {classnames_file} not found, using default num_classes=102")
        return 102


def build_tuner_without_data(cfg, model, num_classes=102):
    """构建tuner但不加载数据"""
    import math
    
    device = next(model.parameters()).device
    
    # 构建文本prompt（简化版，不需要实际数据）
    if cfg.coop:
        use_gate = getattr(cfg.l, "gate", False)
        csc = getattr(cfg, "coop_csc", False)
        if cfg.coop_init is None:
            ctx_len = cfg.coop_len if hasattr(cfg, 'coop_len') else cfg.coop_ctx_len
            cls_pos = cfg.coop_cls_pos
            
            if cls_pos == "front":
                template = "{}" + " X" * ctx_len + "."
                ctx_loc = list(range(-ctx_len - 1, -1))
            elif cls_pos == "middle":
                ctx_len_left, ctx_len_right = (ctx_len // 2), (ctx_len + 1) // 2
                template = "X " * ctx_len_left + "{}" + " X" * ctx_len_right + "."
                ctx_loc = list(range(ctx_len_left)) + list(range(-ctx_len_right - 1, -1))
            elif cls_pos == "end":
                template = "X " * ctx_len + "{}."
                ctx_loc = list(range(ctx_len))
            else:
                raise ValueError
            
            model.text_encoder.add_learnable_context(ctx_loc=ctx_loc, use_gate=use_gate, csc=csc, num_classes=num_classes)
    else:
        template = " A photo of  {}, a type of insect pest."
    
    # 为图像和文本编码器添加tuner
    for _name, _cfg in (("image_encoder", cfg.v), ("text_encoder", cfg.l)):
        if not hasattr(model, _name):
            continue
        
        _encoder = getattr(model, _name)
        
        def parse_layers(layers):
            n_layers = len(_encoder.blocks)
            if layers is None:
                return list(range(n_layers))
            elif isinstance(layers, int):
                return list(range(n_layers - layers, n_layers))
            elif isinstance(layers, list):
                return layers
            else:
                return eval(layers)
        
        if _cfg.pt:
            layers = parse_layers(_cfg.pt_layers)
            prompt_len = _cfg.pt_len or 2 ** max(0, int(math.log2(num_classes / (len(layers)))))
            _encoder.add_learnable_prompt(layers=layers, prompt_len=prompt_len, use_gate=_cfg.gate)
        
        if _cfg.lora:
            layers = parse_layers(_cfg.lora_layers)
            bottle_dim = _cfg.lora_dim or 2 ** max(0, int(math.log2(num_classes / (len(layers) * 4))))
            lora_loc = getattr(_cfg, "lora_loc", "attn")
            _encoder.add_lora(layers=layers, bottle_dim=bottle_dim, loc=lora_loc, use_gate=_cfg.gate)
        
        if _cfg.adapter:
            layers = parse_layers(_cfg.adapter_layers)
            bottle_dim = _cfg.adapter_dim or 2 ** max(0, int(math.log2(num_classes / (len(layers) * 2))))
            _encoder.add_adapter(layers=layers, bottle_dim=bottle_dim, use_gate=_cfg.gate)
    
    return model.tuner


def main():
    # 解析命令行参数或使用默认配置
    if len(sys.argv) > 1:
        data_name = sys.argv[1]
        backbone_name = sys.argv[2] if len(sys.argv) > 2 else "clip_vit_b16"
        method_name = sys.argv[3] if len(sys.argv) > 3 else "dual"
    else:
        # 默认使用 dual.yaml 配置
        data_name = "ip102"
        backbone_name = "clip_vit_b16"
        method_name = "dual"
    
    # 加载配置
    cfg_data_file = os.path.join("./configs/data", data_name + ".yaml")
    cfg_backbone_file = os.path.join("./configs/backbone", backbone_name + ".yaml")
    cfg_method_file = os.path.join("./configs/method", method_name + ".yaml")
    
    cfg.defrost()
    cfg.merge_from_file(cfg_data_file)
    cfg.merge_from_file(cfg_backbone_file)
    cfg.merge_from_file(cfg_method_file)
    
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 构建模型（不加载数据）
    print("\n" + "="*60)
    print("Building model...")
    print("="*60)
    
    # 获取类别数
    num_classes = get_num_classes(cfg)
    print(f"Number of classes: {num_classes}")
    
    # 构建模型和tuner
    model, device = build_model_without_data(cfg)
    tuner = build_tuner_without_data(cfg, model, num_classes)
    
    # 移动到设备
    model = model.to(device)
    
    # 计算参数量
    print("\n" + "="*60)
    print("Parameter Count")
    print("="*60)
    
    # 总参数量（模型所有参数）
    total_model_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {format_number(total_model_params)} ({total_model_params:,})")
    
    # 训练参数量（tuner中的参数）
    tuner_params = count_tuner_parameters(tuner)
    print(f"Trainable parameters (tuner): {format_number(tuner_params)} ({tuner_params:,})")
    
    # 打印详细的tuner参数
    print("\nDetailed tuner parameters:")
    for name, param in tuner.named_parameters():
        print(f"  {name}: {format_number(param.numel())} ({param.numel():,})")
    
    # 计算FLOPs
    print("\n" + "="*60)
    print("FLOPs Calculation")
    print("="*60)
    
    # 获取输入分辨率
    resolution = cfg.resolution
    input_shape = (1, 3, resolution, resolution)
    print(f"Input shape: {input_shape}")
    
    print("\nNote: FLOPs计算的是整个模型的前向传播计算量，包括冻结的backbone参数。")
    print("虽然只有tuner参数可训练，但推理时仍需要计算整个模型。")
    
    # 使用 thop 计算总FLOPs
    total_flops = None
    if HAS_THOP:
        print("\nUsing thop to calculate total FLOPs (including frozen backbone)...")
        try:
            flops, params = calculate_flops_thop(model, input_shape, num_classes)
            if flops is not None:
                total_flops = flops
                flops_formatted, _ = clever_format([flops, params], "%.3f")
                print(f"Total FLOPs (entire model): {flops_formatted[0]} ({flops:,.0f})")
        except Exception as e:
            print(f"Error calculating FLOPs with thop: {e}")
            import traceback
            traceback.print_exc()
    
    # 估算tuner增量FLOPs
    print("\nEstimating tuner-only FLOPs (incremental computation)...")
    try:
        tuner_flops = estimate_tuner_flops(cfg, num_classes, resolution)
        if tuner_flops > 0:
            tuner_flops_formatted = format_number(tuner_flops)
            print(f"Tuner-only FLOPs (estimated): {tuner_flops_formatted} ({tuner_flops:,.0f})")
            if total_flops:
                percentage = (tuner_flops / total_flops) * 100
                print(f"Tuner FLOPs / Total FLOPs: {percentage:.2f}%")
    except Exception as e:
        print(f"Error estimating tuner FLOPs: {e}")
        import traceback
        traceback.print_exc()
    
    # 使用 fvcore 计算 FLOPs
    if HAS_FVCORE:
        print("\nUsing fvcore to calculate FLOPs...")
        try:
            total_flops = calculate_flops_fvcore(model, input_shape)
            if total_flops is not None:
                flops_formatted = format_number(total_flops)
                print(f"FLOPs: {flops_formatted} ({total_flops:,.0f})")
        except Exception as e:
            print(f"Error calculating FLOPs with fvcore: {e}")
    
    if not HAS_THOP and not HAS_FVCORE:
        print("\nNo FLOPs calculation library available.")
        print("Install one of: pip install thop  or  pip install fvcore")
    
    # 总结
    print("\n" + "="*60)
    print("Summary")
    print("="*60)
    print(f"Dataset: {cfg.dataset}")
    print(f"Backbone: {cfg.backbone}")
    print(f"Method: {method_name}")
    print(f"Resolution: {resolution}x{resolution}")
    print(f"Trainable Parameters: {format_number(tuner_params)} ({tuner_params:,})")
    print(f"Total Parameters: {format_number(total_model_params)} ({total_model_params:,})")
    print(f"Trainable / Total Parameters: {(tuner_params/total_model_params)*100:.2f}%")
    
    if HAS_THOP:
        try:
            flops, _ = calculate_flops_thop(model, input_shape, num_classes)
            if flops is not None:
                flops_formatted, _ = clever_format([flops], "%.3f")
                print(f"Total FLOPs: {flops_formatted[0]} ({flops:,.0f})")
        except:
            pass
    
    try:
        tuner_flops = estimate_tuner_flops(cfg, num_classes, resolution)
        if tuner_flops > 0:
            tuner_flops_formatted = format_number(tuner_flops)
            print(f"Tuner-only FLOPs (estimated): {tuner_flops_formatted} ({tuner_flops:,.0f})")
    except:
        pass
    
    print("="*60)


if __name__ == "__main__":
    main()

