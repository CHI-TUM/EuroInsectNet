from typing import Optional

import torch
from transformers import ASTConfig
from transformers import ASTModel as ASTBaseModel

from .abstract_model import AbstractModel


class ASTModel(AbstractModel):
    def __init__(
        self,
        output_dim: int,
        num_hidden_layers: int = 12,
        hidden_size: int = 128,
        dropout: float = 0.5,
        transfer: Optional[str] = None,
    ) -> None:
        """Audio Speech Transformer (AST) model. For more information see:
        https://huggingface.co/docs/transformers/v4.31.0/en/model_doc/audio-spectrogram-transformer

        Args:
            output_dim: Output dimension of the model.
            num_hidden_layers: Number of hidden layers in the transformer.
                Defaults to 12.
            hidden_size: Hidden size of the linear layer. Defaults to 128.
            dropout: Dropout rate. Defaults to 0.5.
            transfer: Name of the pretrained model to load. If None, the default
                AST fine-tuned on AudioSet is used. Defaults to None.
                For more information see:
                https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
        """
        super().__init__(output_dim)
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.transfer = transfer
        if self.transfer is not None:
            self.model = ASTBaseModel.from_pretrained(
                self.transfer,
                num_hidden_layers=num_hidden_layers,
            )
        else:
            config = ASTConfig(
                num_hidden_layers=num_hidden_layers,
            )
            self.model = ASTBaseModel(config)
        layers = [
            torch.nn.Linear(self.model.config.hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, output_dim),
        ]
        self.out = torch.nn.Sequential(*layers)

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).last_hidden_state.mean(1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(features)
        x = self.out(x)
        return x


def convert_ssast_state_dict_to_astmodel(pretrained_dict, layers: int = 12):
    """
    Taken from: https://huggingface.co/blog/Syoy/use-ssast-model-weights-with-huggingface
    """
    conversion_dict = {
        'module.v.cls_token': 'embeddings.cls_token',
        'module.v.dist_token': 'embeddings.distillation_token',
        'module.v.pos_embed': 'embeddings.position_embeddings',
        'module.v.patch_embed.proj.weight': 'embeddings.patch_embeddings.projection.weight',
        'module.v.patch_embed.proj.bias': 'embeddings.patch_embeddings.projection.bias',
        'module.v.norm.weight': 'layernorm.weight',
        'module.v.norm.bias': 'layernorm.bias',
    }

    for i in range(layers):
        conversion_dict[
            f'module.v.blocks.{i}.norm1.weight'] = f'encoder.layer.{i}.layernorm_before.weight'
        conversion_dict[
            f'module.v.blocks.{i}.norm1.bias'] = f'encoder.layer.{i}.layernorm_before.bias'
        conversion_dict[f'module.v.blocks.{i}.attn.qkv.weight'] = [
            f'encoder.layer.{i}.attention.attention.query.weight',
            f'encoder.layer.{i}.attention.attention.key.weight',
            f'encoder.layer.{i}.attention.attention.value.weight'
        ]
        conversion_dict[f'module.v.blocks.{i}.attn.qkv.bias'] = [
            f'encoder.layer.{i}.attention.attention.query.bias',
            f'encoder.layer.{i}.attention.attention.key.bias',
            f'encoder.layer.{i}.attention.attention.value.bias'
        ]
        conversion_dict[
            f'module.v.blocks.{i}.attn.proj.weight'] = f'encoder.layer.{i}.attention.output.dense.weight'
        conversion_dict[
            f'module.v.blocks.{i}.attn.proj.bias'] = f'encoder.layer.{i}.attention.output.dense.bias'
        conversion_dict[
            f'module.v.blocks.{i}.norm2.weight'] = f'encoder.layer.{i}.layernorm_after.weight'
        conversion_dict[
            f'module.v.blocks.{i}.norm2.bias'] = f'encoder.layer.{i}.layernorm_after.bias'
        conversion_dict[
            f'module.v.blocks.{i}.mlp.fc1.weight'] = f'encoder.layer.{i}.intermediate.dense.weight'
        conversion_dict[
            f'module.v.blocks.{i}.mlp.fc1.bias'] = f'encoder.layer.{i}.intermediate.dense.bias'
        conversion_dict[
            f'module.v.blocks.{i}.mlp.fc2.weight'] = f'encoder.layer.{i}.output.dense.weight'
        conversion_dict[
            f'module.v.blocks.{i}.mlp.fc2.bias'] = f'encoder.layer.{i}.output.dense.bias'
    

    converted_dict = {}
    for key, value in pretrained_dict.items():
        if key in conversion_dict:
            mapped_key = conversion_dict[key]
            if isinstance(mapped_key, list):
                # Assuming value is split equally among q, k, v if it's a concatenated tensor
                split_size = value.shape[0] // 3
                converted_dict[mapped_key[0]] = value[:split_size]
                converted_dict[mapped_key[1]] = value[split_size:2 * split_size]
                converted_dict[mapped_key[2]] = value[2 * split_size:]
            else:
                converted_dict[mapped_key] = value

    return converted_dict

class SSASTModel(AbstractModel):
    def __init__(
        self,
        output_dim: int,
        num_hidden_layers: int = 12,
        hidden_size: int = 128,
        dropout: float = 0.5,
        transfer: Optional[str] = None,
    ) -> None:
        """Audio Speech Transformer (AST) model. For more information see:
        https://huggingface.co/docs/transformers/v4.31.0/en/model_doc/audio-spectrogram-transformer

        Args:
            output_dim: Output dimension of the model.
            num_hidden_layers: Number of hidden layers in the transformer.
                Defaults to 12.
            hidden_size: Hidden size of the linear layer. Defaults to 128.
            dropout: Dropout rate. Defaults to 0.5.
            transfer: Name of the pretrained model to load. If None, the default
                AST fine-tuned on AudioSet is used. Defaults to None.
                For more information see:
                https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593
        """
        super().__init__(output_dim)
        self.num_hidden_layers = num_hidden_layers
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.transfer = transfer

        config = ASTConfig(
            architectures=["ASTModel"],
            frequency_stride=16,
            time_stride=16,
            hidden_size=768,
            max_length=1024,
            num_attention_heads=12,
            num_hidden_layers=12,
            num_mel_bins=128,
            qkv_bias=True
        )
        self.model = ASTBaseModel(config=config)
        ssast_state_dict = torch.load("/path/to/CoarseSoundNet/downloaded_weights/SSAST-Base-Patch-400.pth")
        converted = convert_ssast_state_dict_to_astmodel(ssast_state_dict)
        self.model.load_state_dict(converted)

        layers = [
            torch.nn.Linear(self.model.config.hidden_size, hidden_size),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size, output_dim),
        ]
        self.out = torch.nn.Sequential(*layers)

    def embeddings(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).last_hidden_state.mean(1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(features)
        x = self.out(x)
        return x
