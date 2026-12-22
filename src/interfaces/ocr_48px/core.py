"""
48px OCR 核心模型

包含完整的模型定义和 Beam Search 推理
"""

from typing import List, Optional

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from .xpos import XPOS


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, layer_scale_init_value=1e-6, ks=7, padding=3):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=ks, padding=padding, groups=dim)
        self.norm = nn.BatchNorm2d(dim, eps=1e-6)
        self.pwconv1 = nn.Conv2d(dim, 4 * dim, 1, 1, 0)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(4 * dim, dim, 1, 1, 0)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(1, dim, 1, 1), 
                                    requires_grad=True) if layer_scale_init_value > 0 else None

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.gamma is not None:
            x = self.gamma * x
        x = input + x
        return x


class ConvNext_FeatureExtractor(nn.Module):
    def __init__(self, img_height=48, in_dim=3, dim=512, n_layers=12):
        super().__init__()
        base = dim // 8
        self.stem = nn.Sequential(
            nn.Conv2d(in_dim, base, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm2d(base),
            nn.ReLU(),
            nn.Conv2d(base, base * 2, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(),
            nn.Conv2d(base * 2, base * 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(base * 2),
            nn.ReLU(),
        )
        self.block1 = self._make_layers(base * 2, 4)
        self.down1 = nn.Sequential(
            nn.Conv2d(base * 2, base * 4, kernel_size=2, stride=2, padding=0),
            nn.BatchNorm2d(base * 4),
            nn.ReLU(),
        )
        self.block2 = self._make_layers(base * 4, 12)
        self.down2 = nn.Sequential(
            nn.Conv2d(base * 4, base * 8, kernel_size=(2, 1), stride=(2, 1), padding=(0, 0)),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(),
        )
        self.block3 = self._make_layers(base * 8, 10, ks=5, padding=2)
        self.down3 = nn.Sequential(
            nn.Conv2d(base * 8, base * 8, kernel_size=(2, 1), stride=(2, 1), padding=(0, 0)),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(),
        )
        self.block4 = self._make_layers(base * 8, 8, ks=3, padding=1)
        self.down4 = nn.Sequential(
            nn.Conv2d(base * 8, base * 8, kernel_size=(3, 1), stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(base * 8),
            nn.ReLU(),
        )

    def _make_layers(self, dim, n, ks=7, padding=3):
        layers = []
        for i in range(n):
            layers.append(ConvNeXtBlock(dim, ks=ks, padding=padding))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.down1(x)
        x = self.block2(x)
        x = self.down2(x)
        x = self.block3(x)
        x = self.down3(x)
        x = self.block4(x)
        x = self.down4(x)
        return x


class XposMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, self_attention=False, encoder_decoder_attention=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5

        self.self_attention = self_attention
        self.encoder_decoder_attention = encoder_decoder_attention
        assert self.self_attention ^ self.encoder_decoder_attention

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=True)
        self.xpos = XPOS(self.head_dim, embed_dim)
        self.batch_first = True
        self._qkv_same_embed_dim = True
        self.in_proj_bias = None
        self.in_proj_weight = None

    def _heads(self, x):
        return x.view(*x.shape[:2], self.num_heads, self.head_dim).transpose(1, 2)

    def project_kv(self, key, value, offset=0):
        k = self.xpos(self._heads(self.k_proj(key)), offset=offset, downscale=True)
        return k, self._heads(self.v_proj(value))

    def attend(self, query, kv, key_padding_mask=None, attn_mask=None, q_offset=0):
        k, v = kv
        q = self.xpos(self._heads(self.q_proj(query) * self.scaling), offset=q_offset)
        if q.size(0) != k.size(0):
            # 同一行的候选在同一个位置解码。只合并查询，原图特征不复制。
            q = q.reshape(k.size(0), -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-1, -2)
        if attn_mask is not None:
            scores = torch.nan_to_num(scores) + attn_mask
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :].bool(), -torch.inf)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).type_as(scores)
        output = (weights @ v).transpose(1, 2).reshape_as(query)
        return self.out_proj(output), weights

    def forward(self, query, key, value, key_padding_mask=None, attn_mask=None,
                need_weights=False, is_causal=False, k_offset=0, q_offset=0):
        output, weights = self.attend(
            query, self.project_kv(key, value, k_offset), key_padding_mask, attn_mask, q_offset,
        )
        return output, weights.flatten(0, 1) if need_weights else None


def transformer_encoder_forward(
    self,
    src: torch.Tensor,
    src_mask: Optional[torch.Tensor] = None,
    src_key_padding_mask: Optional[torch.Tensor] = None,
    is_causal: bool = False) -> torch.Tensor:
    x = src
    if self.norm_first:
        x = x + self._sa_block(self.norm1(x), src_mask, src_key_padding_mask)
        x = x + self._ff_block(self.norm2(x))
    else:
        x = self.norm1(x + self._sa_block(x, src_mask, src_key_padding_mask))
        x = self.norm2(x + self._ff_block(x))
    return x




class OCR(nn.Module):
    def __init__(self, dictionary, max_len):
        super(OCR, self).__init__()
        self.max_len = max_len
        self.dictionary = dictionary
        self.dict_size = len(dictionary)
        embd_dim = 320
        nhead = 4
        
        self.backbone = ConvNext_FeatureExtractor(48, 3, embd_dim)
        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        
        for i in range(4):
            encoder = nn.TransformerEncoderLayer(embd_dim, nhead, dropout=0, batch_first=True, norm_first=True)
            encoder.self_attn = XposMultiheadAttention(embd_dim, nhead, self_attention=True)
            encoder.forward = transformer_encoder_forward
            self.encoders.append(encoder)
        self.encoders.forward = self.encoder_forward
        
        for i in range(5):
            decoder = nn.TransformerDecoderLayer(embd_dim, nhead, dropout=0, batch_first=True, norm_first=True)
            decoder.self_attn = XposMultiheadAttention(embd_dim, nhead, self_attention=True)
            decoder.multihead_attn = XposMultiheadAttention(embd_dim, nhead, encoder_decoder_attention=True)
            self.decoders.append(decoder)
        self.decoders.forward = self.decoder_forward
        
        self.embd = nn.Embedding(self.dict_size, embd_dim)
        self.pred1 = nn.Sequential(nn.Linear(embd_dim, embd_dim), nn.GELU(), nn.Dropout(0.15))
        self.pred = nn.Linear(embd_dim, self.dict_size)
        self.pred.weight = self.embd.weight
        self.color_pred1 = nn.Sequential(nn.Linear(embd_dim, 64), nn.ReLU())
        self.color_pred_fg = nn.Linear(64, 3)
        self.color_pred_bg = nn.Linear(64, 3)
        self.color_pred_fg_ind = nn.Linear(64, 2)
        self.color_pred_bg_ind = nn.Linear(64, 2)

    def encoder_forward(self, memory, encoder_mask):
        for layer in self.encoders:
            memory = layer(layer, src=memory, src_key_padding_mask=encoder_mask)
        return memory

    def decoder_forward(
        self,
        embd: torch.Tensor,
        cached_activations: torch.Tensor,
        memory: list[tuple[torch.Tensor, torch.Tensor]],
        memory_mask: torch.BoolTensor,
        step: int
    ):
        tgt = embd

        for l, layer in enumerate(self.decoders):
            cached_activations[:, l, step, :] = tgt.squeeze(1)
            history = layer.norm1(cached_activations[:, l, :step + 1])
            tgt = tgt + layer.self_attn(history[:, -1:], history, history, q_offset=step)[0]
            tgt = tgt + layer.multihead_attn.attend(layer.norm2(tgt), memory[l], memory_mask, q_offset=step)[0]
            tgt = tgt + layer._ff_block(layer.norm3(tgt))

        cached_activations[:, l+1, step, :] = tgt.squeeze(1)
        return tgt.squeeze_(1), cached_activations

    def infer_beam_batch_tensor(self, img: torch.FloatTensor, img_widths: List[int],
                                beams_k: int = 5, start_tok=1, end_tok=2, max_seq_length=384):
        """按输入行独立解码，每轮仅保留该行得分最高的 k 条路径。"""
        N, C, H, width = img.shape
        assert H == 48 and C == 3
        device = img.device
        # 卷积每次处理约百万像素以内的完整行。右侧留白和解码批次不变。
        chunk = max(1, 1024**2 // (H * width))
        if N <= chunk:
            memory = self.backbone(img)
        else:
            memory = torch.cat([self.backbone(part) for part in img.split(chunk)])
        memory = einops.rearrange(memory, 'N C 1 W -> N W C')
        lengths = torch.tensor([(w + 3) // 4 + 2 for w in img_widths], device=device)
        input_mask = torch.arange(memory.size(1), device=device) >= lengths[:, None]
        memory = self.encoders(memory, input_mask)

        active = list(range(N))
        completed = [None] * N
        scores = None
        out_idx = torch.full((N, 1), start_tok, dtype=torch.long, device=device)
        cache = torch.zeros(N, len(self.decoders) + 1, max_seq_length, memory.size(-1), device=device)

        # 每个解码层的图像特征只投影一次，同一行的候选与后续解码步共用。
        memory = [layer.multihead_attn.project_kv(memory, memory) for layer in self.decoders]
        for step in range(max_seq_length):
            decoded, cache = self.decoders(self.embd(out_idx[:, -1:]), cache, memory, input_mask, step)
            values, tokens = self.pred(self.pred1(decoded)).log_softmax(-1).topk(beams_k, dim=1)
            count = len(active)
            if scores is None:
                scores = values
                next_tokens = tokens.reshape(-1, 1)
                out_idx = out_idx.repeat_interleave(beams_k, dim=0)
                cache = cache.repeat_interleave(beams_k, dim=0)
            else:
                # 已结束的路径只保留一次，不能复制成 k 条挤掉其他候选。
                ended = out_idx[:, -1] == end_tok
                values[ended, 0] = 0
                values[ended, 1:] = -torch.inf
                tokens[ended, 0] = end_tok
                scores, choices = (scores.reshape(-1, 1) + values).view(count, -1).topk(beams_k, dim=1)
                next_tokens = tokens.view(count, -1).gather(1, choices).reshape(-1, 1)
                # 候选会换位或来自同一条路径，令牌和已解码的各层历史必须同步。
                offsets = torch.arange(count, device=device)[:, None] * beams_k
                parents = (offsets + choices // beams_k).reshape(-1)
                out_idx = out_idx.index_select(0, parents)
                cache[:, :, :step + 1] = cache[:, :, :step + 1].index_select(0, parents)
            out_idx = torch.cat((out_idx, next_tokens), dim=1)

            if step + 1 == max_seq_length:
                done = list(range(count))
            else:
                # 累计对数概率只会降低。只有第一名已结束时，后续字符才不影响胜出者。
                done = (next_tokens[::beams_k, 0] == end_tok).nonzero(as_tuple=True)[0].tolist()
            if not done:
                continue
            for i in done:
                best = i * beams_k
                # 颜色只用最后一层，切断对整批解码缓存的引用。
                features = cache[best, -1, :step + 1].clone()
                completed[active[i]] = out_idx[best, 1:], scores[i, 0].exp().item(), features
            if len(done) == count:
                break

            keep = [i for i in range(count) if i not in done]
            active = [active[i] for i in keep]
            rows = torch.tensor([i * beams_k + j for i in keep for j in range(beams_k)], device=device)
            out_idx = out_idx.index_select(0, rows)
            lines = torch.tensor(keep, device=device)
            scores = scores.index_select(0, lines)
            memory = [(k.index_select(0, lines), v.index_select(0, lines)) for k, v in memory]
            input_mask = input_mask.index_select(0, lines)
            cache = cache.index_select(0, rows)

        result = []
        for ids, prob, features in completed:
            color = self.color_pred1(features)
            result.append((
                ids, prob, self.color_pred_fg(color), self.color_pred_bg(color),
                self.color_pred_fg_ind(color), self.color_pred_bg_ind(color),
            ))
        return result
