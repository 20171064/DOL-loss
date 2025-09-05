import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import functional as F
from torch.nn import Parameter

class POSNEGMultiheadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(POSNEGMultiheadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "Embedding dimension must be divisible by num_heads"

        self.qkv_proj = nn.modules.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.modules.Linear(embed_dim, embed_dim)
        self.out_proj_neg = nn.modules.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None, before_softmax = False, diffproj = False):
        batch_size, seq_length, embed_dim = x.size()
        
        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        attn_weights = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))

        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ v
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, embed_dim)

        output = self.out_proj(attn_output)
        
        if before_softmax:
            neg_attn_weights = torch.softmax( -attn_weights, dim=-1)
            neg_attn_output = neg_attn_weights @ v
            neg_attn_output = neg_attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, embed_dim)
            if diffproj:
                neg_output = self.out_proj_neg(neg_attn_output)
            else:
                neg_output = self.out_proj(neg_attn_output)
        else: 
            neg_attn_weights = (1-attn_weights)/(1-attn_weights).sum(dim = -1).unsqueeze(3)
            # neg_attn_weights = (1-attn_weights)
            neg_attn_output = neg_attn_weights @ v
            neg_attn_output = neg_attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, embed_dim)
            if diffproj:
                neg_output = self.out_proj_neg(neg_attn_output)
            else:
                neg_output = self.out_proj(neg_attn_output)

        return output, neg_output, attn_weights, neg_attn_weights
    
class MultiheadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, batch_first = True):
        super(MultiheadSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        assert self.head_dim * num_heads == embed_dim, "Embedding dimension must be divisible by num_heads"

        self.qkv_proj = nn.modules.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.modules.Linear(embed_dim, embed_dim)
        self.dropout = nn.modules.Dropout(dropout, inplace= False)
        self.scale = self.head_dim ** -0.5

    def forward(self, x, mask=None):
        batch_size, seq_length, embed_dim = x.size()
        
        qkv = self.qkv_proj(x)
        qkv = qkv.view(batch_size, seq_length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        attn_weights = (q @ k.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        
        attn_weights = torch.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ v
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, embed_dim)

        output = self.out_proj(attn_output)
        
        return output, attn_weights
    
class NoWeightSelfAttention(nn.Module):
    def __init__(self, embed_dim, dropout=0.1, batch_first = True, config = None):
        super(NoWeightSelfAttention, self).__init__()
        self.embed_dim = embed_dim
        # self.num_heads = num_heads
        self.head_dim = embed_dim 
        self.config = config
        if config.noattnfc:
            self.out_proj = None
        if config.normfc:
            self.out_proj = Parameter(torch.Tensor(embed_dim, 1))
            self.out_proj.data.uniform_(-1, 1).renorm_(2,0,1e-5).mul_(1e5) 
        else:
            self.out_proj = nn.modules.Linear(embed_dim, embed_dim)
        # self.dropout = nn.modules.Dropout(dropout, inplace= False)
        self.scale = self.head_dim ** -0.5

    def forward(self, q, k ,v ,mask=None, need_weights = True):
        batch_size, seq_length, embed_dim = q.size()
        
        # qkv = self.qkv_proj(x)
        # qkv = qkv.view(batch_size, seq_length, 3, self.num_heads, self.head_dim)
        # q, k, v = qkv.permute(2, 0, 3, 1, 4)

        # attn_weights = (q @ k.transpose(-2, -1)) * self.scale

        # if mask is not None:
        #     attn_weights = attn_weights.masked_fill(mask == 0, float('-inf'))
        if 'qk' in self.config.noweight_normalize:
            q = F.normalize(q, p=2, dim = 2)
            k = F.normalize(k, p=2, dim = 2)
            if 'v' in self.config.noweight_normalize:
                v = F.normalize(v, p=2, dim = 2)
        attn_weights = torch.matmul(q, k.transpose(1,2)) * self.scale
        attn_weights = torch.softmax(attn_weights, dim=-1)
        # attn_weights = self.dropout(attn_weights)

        attn_output = attn_weights @ v
        attn_output = attn_output.contiguous().view(batch_size, seq_length, embed_dim)
        if self.config.noattnfc:
            output = attn_output
        elif self.config.normfc:
            a_out = F.normalize(attn_output, p=2, dim=2)
            out_proj = F.normalize(self.out_proj, p=2, dim=0)
            dist = F.linear(a_out, out_proj.t())
            output = attn_output*dist
        else:
            output = self.out_proj(attn_output)
        if need_weights:
            return output, attn_weights
        else:
            return output, None