import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY
import numbers
from einops import rearrange

class ConvBlock(torch.nn.Module):
    def __init__(self, input_size, output_size, kernel_size=3, stride=1, padding=1, bias=True, activation='prelu',
                 norm=None):
        super(ConvBlock, self).__init__()
        self.conv = torch.nn.Conv2d(input_size, output_size, kernel_size, stride, padding, bias=bias)

        self.norm = norm
        if self.norm == 'batch':
            self.bn = torch.nn.BatchNorm2d(output_size)
        elif self.norm == 'instance':
            self.bn = torch.nn.InstanceNorm2d(output_size)

        self.activation = activation
        if self.activation == 'relu':
            self.act = torch.nn.ReLU(True)
        elif self.activation == 'prelu':
            self.act = torch.nn.PReLU()
        elif self.activation == 'lrelu':
            self.act = torch.nn.LeakyReLU(0.2, True)
        elif self.activation == 'tanh':
            self.act = torch.nn.Tanh()
        elif self.activation == 'sigmoid':
            self.act = torch.nn.Sigmoid()

    def forward(self, x):
        if self.norm is not None:
            out = self.bn(self.conv(x))
        else:
            out = self.conv(x)

        if self.activation != 'no':
            return self.act(out)
        else:
            return out


class DeconvBlock(torch.nn.Module):
    def __init__(self, input_size, output_size, kernel_size=4, stride=2, padding=1, bias=True, activation='prelu',
                 norm=None):
        super(DeconvBlock, self).__init__()
        self.deconv = torch.nn.ConvTranspose2d(input_size, output_size, kernel_size, stride, padding, bias=bias)

        self.norm = norm
        if self.norm == 'batch':
            self.bn = torch.nn.BatchNorm2d(output_size)
        elif self.norm == 'instance':
            self.bn = torch.nn.InstanceNorm2d(output_size)

        self.activation = activation
        if self.activation == 'relu':
            self.act = torch.nn.ReLU(True)
        elif self.activation == 'prelu':
            self.act = torch.nn.PReLU()
        elif self.activation == 'lrelu':
            self.act = torch.nn.LeakyReLU(0.2, True)
        elif self.activation == 'tanh':
            self.act = torch.nn.Tanh()
        elif self.activation == 'sigmoid':
            self.act = torch.nn.Sigmoid()

    def forward(self, x):
        if self.norm is not None:
            out = self.bn(self.deconv(x))
        else:
            out = self.deconv(x)

        if self.activation is not None:
            return self.act(out)
        else:
            return out

class UNetConvBlock(nn.Module):
    def __init__(self, in_chans, out_chans):
        super(UNetConvBlock, self).__init__()
        block = []

        block.append(nn.Conv2d(in_chans, out_chans, kernel_size=4, stride=2, padding=1))
        block.append(nn.ReLU())

        self.block = nn.Sequential(*block)

    def forward(self, x):
        # print("输入size：")
        # print(x.size())
        out = self.block(x)
        # print("输出size：")
        # print(out.size())
        return out

##############################ADD#########################################

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias

class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)
    
class ResUNetConvBlock(nn.Module):
    def __init__(self, in_chans, out_chans):
        super(ResUNetConvBlock, self).__init__()
        block = []
        block.append(nn.Conv2d(in_chans, out_chans, kernel_size=1, stride=1, padding=0))
        block.append(nn.Conv2d(in_chans, out_chans, kernel_size=3, stride=1, padding=1))
        block.append(nn.ReLU())

        self.block = nn.Sequential(*block)

    def forward(self, x):
        out = self.block(x)
        out = out + x
        return out

class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()
        self.resconv = ResUNetConvBlock(in_chans=dim, out_chans=dim)
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn1 = Attention1(dim, num_heads, bias)
        self.attn2 = Attention2(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        temp0 = self.norm1(x)
        temp1 = self.attn1(temp0)
        temp2 = self.attn2(temp0)
        x = x + torch.cat([temp1, temp2], dim=1)
        x = x + self.ffn(self.norm2(x))
        return x

##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA) # Channel attention mechanism
class Attention1(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention1, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim//2, dim//2, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        half_c = c // 2
        q = q[:, half_c:, :, :] ##Attenion1 去后面半个通道来操作
        k = k[:, half_c:, :, :] ##
        v = v[:, half_c:, :, :] ##
        
        q = rearrange(q, 'b (head half_c) h w -> b head half_c (h w)', head=self.num_heads) # 将宽高合并为一个维度
        k = rearrange(k, 'b (head half_c) h w -> b head half_c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head half_c) h w -> b head half_c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
        
        attn = (q @ k.transpose(-2, -1)) * self.temperature #第二个维度和倒数第一个维度互换
        attn = attn.softmax(dim=-1)
        
        out = (attn @ v)
        
        out = rearrange(out, 'b head half_c (h w) -> b (head half_c) h w', head=self.num_heads, h=h, w=w)
        out = self.project_out(out)
        return out

## Multi-DConv Head Transposed Self-Attention (MDTA) # Spatial attention mechanism
class Attention2(nn.Module):
    def __init__(self, dim, num_heads=8, bias=False,shared_refine_att=None,qk_norm=1):
        super(Attention2, self).__init__()
        self.conv1 = conv(dim, dim, kernel_size=1, bias=bias)
        self.conv2 = conv(dim, 3, kernel_size=1, bias=bias)
        self.norm=qk_norm
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        #self.Leakyrelu=nn.LeakyReLU(negative_slope=0.01,inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim//2, dim//2, kernel_size=1, bias=bias)
        if num_heads == 8:
            crpe_window = {
                3: 2,
                5: 3,
                7: 3
            }
        elif num_heads == 1:
            crpe_window = {
                3: 1,
            }
        elif num_heads == 2:
            crpe_window = {
                3: 2,
            }
        elif num_heads == 4:
            crpe_window = {
                3: 2,
                5: 2,
            }
        self.refine_att = refine_att(Ch=dim // 2 // num_heads,
                                     h=num_heads,
                                     window=crpe_window)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        

        half_c = c // 2
        q = q[:, :half_c, :, :] ## Attention1 取前面半个通道来操作
        k = k[:, :half_c, :, :]
        v = v[:, :half_c, :, :]
    
        q = rearrange(q, 'b (head half_c) h w -> b head (h w) half_c', head=self.num_heads)
        k = rearrange(k, 'b (head half_c) h w -> b head half_c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head half_c) h w -> b head (h w) half_c', head=self.num_heads)

        
          
        #q = torch.nn.functional.normalize(q, dim=-1)
        q_norm=torch.norm(q,p=2,dim=-1,keepdim=True)/self.norm+1e-6
        q=torch.div(q,q_norm)
        k_norm=torch.norm(k,p=2,dim=-2,keepdim=True)/self.norm+1e-6
        k=torch.div(k,k_norm)
        #k = torch.nn.functional.normalize(k, dim=-2)

        refine_weight = self.refine_att(q, k, v, size=(h, w))
        #refine_weight=self.Leakyrelu(refine_weight)
        refine_weight = self.sigmoid(refine_weight)
        attn = k@v
        #softattn = attn.softmax(dim=-1)

        #print(torch.sum(k, dim=-1).unsqueeze(3).shape)
        out_numerator = torch.sum(v, dim=-2).unsqueeze(2)+(q@attn)
        out_denominator = torch.full((h*w,half_c//self.num_heads),h*w).to(q.device)\
                          +q@torch.sum(k, dim=-1).unsqueeze(3).repeat(1,1,1,half_c//self.num_heads)+1e-6

        #out=torch.div(out_numerator,out_denominator)*self.temperature*refine_weight
        #print("out_denominator", out_denominator.shape)
        out = torch.div(out_numerator, out_denominator) * self.temperature
        out = out* refine_weight
        out = rearrange(out, 'b head (h w) c-> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)

        #out = out + x
        return out

##########################################################################
class MDTA(nn.Module):
    def __init__(self, dim, num_heads=8, bias=False,shared_refine_att=None,qk_norm=1):
        super(MDTA, self).__init__()
        self.conv1 = conv(dim, dim, kernel_size=1, bias=bias)
        self.conv2 = conv(dim, 3, kernel_size=1, bias=bias)
        self.norm=qk_norm
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        #self.Leakyrelu=nn.LeakyReLU(negative_slope=0.01,inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        if num_heads == 8:
            crpe_window = {
                3: 2,
                5: 3,
                7: 3
            }
        elif num_heads == 1:
            crpe_window = {
                3: 1,
            }
        elif num_heads == 2:
            crpe_window = {
                3: 2,
            }
        elif num_heads == 4:
            crpe_window = {
                3: 2,
                5: 2,
            }
        self.refine_att = refine_att(Ch=dim // num_heads,
                                     h=num_heads,
                                     window=crpe_window)

    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img

        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head (h w) c', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head (h w) c', head=self.num_heads)

        #q = torch.nn.functional.normalize(q, dim=-1)
        q_norm=torch.norm(q,p=2,dim=-1,keepdim=True)/self.norm+1e-6
        q=torch.div(q,q_norm)
        k_norm=torch.norm(k,p=2,dim=-2,keepdim=True)/self.norm+1e-6
        k=torch.div(k,k_norm)
        #k = torch.nn.functional.normalize(k, dim=-2)

        refine_weight = self.refine_att(q,k, v, size=(h, w))
        #refine_weight=self.Leakyrelu(refine_weight)
        refine_weight = self.sigmoid(refine_weight)
        attn = k@v
        #softattn = attn.softmax(dim=-1)

        #print(torch.sum(k, dim=-1).unsqueeze(3).shape)
        out_numerator = torch.sum(v, dim=-2).unsqueeze(2)+(q@attn)
        out_denominator = torch.full((h*w,c//self.num_heads),h*w).to(q.device)\
                          +q@torch.sum(k, dim=-1).unsqueeze(3).repeat(1,1,1,c//self.num_heads)+1e-6

        #out=torch.div(out_numerator,out_denominator)*self.temperature*refine_weight
        out = torch.div(out_numerator, out_denominator) * self.temperature
        out = out* refine_weight
        out = rearrange(out, 'b head (h w) c-> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)

        out = out + x
        return out, img

class refine_att(nn.Module):
    """Convolutional relative position encoding."""
    def __init__(self, Ch, h, window):

        super().__init__()

        if isinstance(window, int):
            # Set the same window size for all attention heads.
            window = {window: h}
            self.window = window
        elif isinstance(window, dict):
            self.window = window
        else:

            raise ValueError()

        self.conv_list = nn.ModuleList()
        self.head_splits = []
        for cur_window, cur_head_split in window.items():
            dilation = 1  # Use dilation=1 at default.
            padding_size = (cur_window + (cur_window - 1) *
                            (dilation - 1)) // 2
            cur_conv=nn.Conv2d(
                cur_head_split * Ch*2,
                cur_head_split,
                kernel_size=(cur_window, cur_window),
                padding=(padding_size, padding_size),
                dilation=(dilation, dilation),
                groups=cur_head_split,
            )



            self.conv_list.append(cur_conv)
            self.head_splits.append(cur_head_split)
        self.channel_splits = [x * Ch*2 for x in self.head_splits]

    def forward(self, q,k, v, size):
        """foward function"""
        B, h, N, Ch = q.shape
        H, W = size

        # We don't use CLS_TOKEN
        q_img = q
        k_img = k
        v_img = v

        # Shape: [B, h, H*W, Ch] -> [B, h*Ch, H, W].
        q_img = rearrange(q_img, "B h (H W) Ch -> B h Ch H W", H=H, W=W)
        k_img = rearrange(k_img, "B h Ch (H W) -> B h Ch H W", H=H, W=W)
        qk_concat=torch.cat((q_img,k_img),2)
        qk_concat= rearrange(qk_concat, "B h Ch H W -> B (h Ch) H W", H=H, W=W)
        # Split according to channels.
        qk_concat_list = torch.split(qk_concat, self.channel_splits, dim=1)
        qk_att_list = [
            conv(x) for conv, x in zip(self.conv_list, qk_concat_list)
        ]

        qk_att = torch.cat(qk_att_list, dim=1)
        # Shape: [B, h*Ch, H, W] -> [B, h, H*W, Ch].
        qk_att = rearrange(qk_att, "B (h Ch) H W -> B h (H W) Ch", h=h)

        return qk_att

##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

##########################################################################

##########################################################################

class UNetUpBlock(nn.Module):
    def __init__(self, in_chans, out_chans, up_mode):
        super(UNetUpBlock, self).__init__()
        if up_mode == 'upconv':
            self.up = nn.ConvTranspose2d(in_chans, out_chans, kernel_size=2, stride=2)
        elif up_mode == 'upsample':
            self.up == nn.Sequential(
                nn.Upsample(mode='bilinear', scale_factor=2),
                nn.Conv2d(in_chans, out_chans, kernel_size=1),
            )
        self.conv_block = nn.Sequential(
            nn.Conv2d(out_chans*2, out_chans, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x, bridge):
        up = self.up(x)
        out = torch.cat([up, bridge], 1)
        out = self.conv_block(out)
        return out


def conv(in_channels, out_channels, kernel_size, bias=False, stride=1):
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=(kernel_size // 2), bias=bias, stride=stride)


## Supervised Attention Module
class SAM(nn.Module):
    def __init__(self, n_feat, kernel_size, bias=False):
        super(SAM, self).__init__()
        self.conv1 = conv(n_feat, n_feat, kernel_size, bias=bias)
        self.conv2 = conv(n_feat, 3, kernel_size, bias=bias)
        self.conv3 = conv(3, n_feat, kernel_size, bias=bias)

    def forward(self, x, x_img):
        x1 = self.conv1(x)
        img = self.conv2(x) + x_img
        x2 = torch.sigmoid(self.conv3(img))
        x1 = x1 * x2
        x1 = x1 + x
        return x1, img




class Decoder_MDCBlock1(torch.nn.Module):
    def __init__(self, num_filter, num_ft, num, kernel_size=4, stride=2, padding=1, bias=True, activation='prelu',
                 norm=None):
        super(Decoder_MDCBlock1, self).__init__()
        self.num_ft = num_ft - 1
        self.down_convs = nn.ModuleList()
        self.up_convs = nn.ModuleList()
        a = num_filter
        for i in range(self.num_ft):
            b = a + 2 ** (num + i)
            self.down_convs.append(ConvBlock(a, b, kernel_size, stride, padding, bias, activation, norm=None))
            self.up_convs.append(DeconvBlock(b, a, kernel_size, stride, padding, bias, activation, norm=None))
            a = b

    def forward(self, ft_h, ft_l_list):
        ft_fusion = ft_h
        for i in range(len(ft_l_list)):
            ft = ft_fusion
            for j in range(self.num_ft - i):
                ft = self.down_convs[j](ft)
            ft = F.interpolate(ft, size=ft_l_list[i].shape[-2:], mode='bilinear')
            ft = ft - ft_l_list[i]
            for j in range(self.num_ft - i):
                ft = self.up_convs[self.num_ft - i - j - 1](ft)
            ft_fusion = F.interpolate(ft_fusion, size=ft.shape[-2:], mode='bilinear')
            ft_fusion = ft_fusion + ft

        return ft_fusion


class Encoder_MDCBlock1(torch.nn.Module):
    def __init__(self, num_filter, num_ft, kernel_size=4, stride=2, padding=1, bias=True, activation='prelu',
                 norm=None):
        super(Encoder_MDCBlock1, self).__init__()

        self.num_ft = num_ft - 1
        self.up_convs = nn.ModuleList()
        self.down_convs = nn.ModuleList()
        a = num_filter
        for i in range(self.num_ft):
            b = a - 2**(num_ft-i)
            self.up_convs.append(DeconvBlock(a, b, kernel_size, stride, padding, bias, activation, norm=None))
            self.down_convs.append(ConvBlock(b, a, kernel_size, stride, padding, bias, activation, norm=None))
            a = b

    def forward(self, ft_l, ft_h_list):
        ft_fusion = ft_l
        for i in range(len(ft_h_list)):
            ft = ft_fusion
            for j in range(self.num_ft - i):
                ft = self.up_convs[j](ft)
            ft = F.interpolate(ft, size=ft_h_list[i].shape[-2:], mode='bilinear')
            ft = ft - ft_h_list[i]
            for j in range(self.num_ft - i):
                # print(j)
                ft = self.down_convs[self.num_ft - i - j - 1](ft)
            ft_fusion = F.interpolate(ft_fusion, size=ft.shape[-2:], mode='bilinear')
            ft_fusion = ft_fusion + ft

        return ft_fusion

class ResBlock(nn.Module):
    def __init__(self, channel):
        super(ResBlock, self).__init__()
        self.layers = nn.Sequential(nn.Conv2d(channel, channel, 3, stride=1, padding=1),
                                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                                    nn.Conv2d(channel, channel, 3, stride=1, padding=1),
                                    nn.LeakyReLU(negative_slope=0.2, inplace=True)
                                    )
        self.conv_1x1 = nn.Conv2d(channel, channel, kernel_size=1, padding=0)

    def forward(self, x):
        out = self.layers(x)
        short = self.conv_1x1(x)
        out = out + short
        return out



class ResBlock_fft_bench(nn.Module):
    def __init__(self, n_feat):
        super(ResBlock_fft_bench, self).__init__()
        self.main = nn.Conv2d(n_feat, n_feat, kernel_size=3, padding=1)
        self.mag = nn.Conv2d(n_feat, n_feat, kernel_size=1, padding=0)
        self.pha = nn.Sequential(
            nn.Conv2d(n_feat, n_feat, kernel_size=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(n_feat, n_feat, kernel_size=1, padding=0),
        )

    def forward(self, x):
        _, _, H, W = x.shape
        fre = torch.fft.rfft2(x, norm='backward')
        mag = torch.abs(fre)
        pha = torch.angle(fre)
        mag_out = self.mag(mag)
        mag_res = mag_out - mag
        pooling = torch.nn.functional.adaptive_avg_pool2d(mag_res, (1, 1))
        pooling = torch.nn.functional.softmax(pooling, dim=1)
        pha1 = pha * pooling
        pha1 = self.pha(pha1)
        pha_out = pha1 + pha
        real = mag_out * torch.cos(pha_out)
        imag = mag_out * torch.sin(pha_out)
        fre_out = torch.complex(real, imag)
        y = torch.fft.irfft2(fre_out, s=(H, W), norm='backward')

        return self.main(x) + y



@ARCH_REGISTRY.register()
class DDFAN(nn.Module):
    def __init__(self, num_in_ch=3, base_channel=16, up_mode='upconv', bias=False):
        super(DDFAN, self).__init__()
        assert up_mode in ('upconv', 'upsample')

        self.layer0 = nn.Conv2d(num_in_ch, base_channel, kernel_size=3, stride=1, padding=1)
        self.layer1 = UNetConvBlock(in_chans=16, out_chans=20)
        self.layer2 = UNetConvBlock(in_chans=20, out_chans=28)
        self.layer3 = UNetConvBlock(in_chans=28, out_chans=44)
        self.layer4 = UNetConvBlock(in_chans=44, out_chans=76)
        self.layer_0 = UNetUpBlock(in_chans=20, out_chans=16, up_mode=up_mode)
        self.layer_1 = UNetUpBlock(in_chans=28, out_chans=20, up_mode=up_mode)
        self.layer_2 = UNetUpBlock(in_chans=44, out_chans=28, up_mode=up_mode)
        self.layer_3 = UNetUpBlock(in_chans=76, out_chans=44, up_mode=up_mode)        
        self.trans0 = TransformerBlock(dim=20, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans1 = TransformerBlock(dim=28, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans2 = TransformerBlock(dim=44, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans3 = TransformerBlock(dim=76, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')

        self.layer0_ = nn.Conv2d(num_in_ch, base_channel, kernel_size=3, stride=1, padding=1)
        self.layer1_ = UNetConvBlock(in_chans=16, out_chans=20)
        self.layer2_ = UNetConvBlock(in_chans=20, out_chans=28)
        self.layer3_ = UNetConvBlock(in_chans=28, out_chans=44)
        self.layer4_ = UNetConvBlock(in_chans=44, out_chans=76)
        self.layer_0_ = UNetUpBlock(in_chans=20, out_chans=16, up_mode=up_mode)
        self.layer_1_ = UNetUpBlock(in_chans=28, out_chans=20, up_mode=up_mode)
        self.layer_2_ = UNetUpBlock(in_chans=44, out_chans=28, up_mode=up_mode)
        self.layer_3_ = UNetUpBlock(in_chans=76, out_chans=44, up_mode=up_mode)
        self.trans0_ = TransformerBlock(dim=16, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans1_ = TransformerBlock(dim=20, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans2_ = TransformerBlock(dim=28, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')
        self.trans3_ = TransformerBlock(dim=44, num_heads=1, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias')

        self.last = nn.Conv2d(base_channel, num_in_ch, kernel_size=1)

        self.fft0 = ResBlock_fft_bench(n_feat=base_channel)
        self.fft1 = ResBlock_fft_bench(n_feat=20)
        self.fft2 = ResBlock_fft_bench(n_feat=28)
        self.fft3 = ResBlock_fft_bench(n_feat=44)
        self.fft4 = ResBlock_fft_bench(n_feat=76)
        self.fft_0 = ResBlock_fft_bench(n_feat=base_channel)
        self.fft_1 = ResBlock_fft_bench(n_feat=20)
        self.fft_2 = ResBlock_fft_bench(n_feat=28)
        self.fft_3 = ResBlock_fft_bench(n_feat=44)

        self.res0 = ResBlock(base_channel)
        self.res1 = ResBlock(20)
        self.res2 = ResBlock(28)
        self.res3 = ResBlock(44)
        self.res4 = ResBlock(76)
        self.res_0 = ResBlock(base_channel)
        self.res_1 = ResBlock(20)
        self.res_2 = ResBlock(28)
        self.res_3 = ResBlock(44)

        self.res0_ = ResBlock(base_channel)
        self.res1_ = ResBlock(20)
        self.res2_ = ResBlock(28)
        self.res3_ = ResBlock(44)
        self.res4_ = ResBlock(76)
        self.res_0_ = ResBlock(base_channel)
        self.res_1_ = ResBlock(20)
        self.res_2_ = ResBlock(28)
        self.res_3_ = ResBlock(44)

        self.csff_enc0 = nn.Conv2d(base_channel, base_channel, kernel_size=1, bias=bias)
        self.csff_enc1 = nn.Conv2d(20, 20, kernel_size=1, bias=bias)
        self.csff_enc2 = nn.Conv2d(28, 28, kernel_size=1, bias=bias)
        self.csff_enc3 = nn.Conv2d(44, 44, kernel_size=1, bias=bias)
        self.csff_dec0 = nn.Conv2d(base_channel, base_channel, kernel_size=1, bias=bias)
        self.csff_dec1 = nn.Conv2d(20, 20, kernel_size=1, bias=bias)
        self.csff_dec2 = nn.Conv2d(28, 28, kernel_size=1, bias=bias)
        self.csff_dec3 = nn.Conv2d(44, 44, kernel_size=1, bias=bias)

        self.fusion1 = Encoder_MDCBlock1(20, 2)
        self.fusion2 = Encoder_MDCBlock1(28, 3)
        self.fusion3 = Encoder_MDCBlock1(44, 4)
        self.fusion4 = Encoder_MDCBlock1(76, 5)
        self.fusion_3 = Decoder_MDCBlock1(44, 2, 5)
        self.fusion_2 = Decoder_MDCBlock1(28, 3, 4)
        self.fusion_1 = Decoder_MDCBlock1(20, 4, 3)
        self.fusion_0 = Decoder_MDCBlock1(base_channel, 5, 2)

        self.fusion1_ = Encoder_MDCBlock1(20, 2)
        self.fusion2_ = Encoder_MDCBlock1(28, 3)
        self.fusion3_ = Encoder_MDCBlock1(44, 4)
        self.fusion4_ = Encoder_MDCBlock1(76, 5)
        self.fusion_3_ = Decoder_MDCBlock1(44, 2, 5)
        self.fusion_2_ = Decoder_MDCBlock1(28, 3, 4)
        self.fusion_1_ = Decoder_MDCBlock1(20, 4, 3)
        self.fusion_0_ = Decoder_MDCBlock1(base_channel, 5, 2)

        self.sam = MDTA(base_channel)
        self.concat = conv(base_channel * 2, base_channel, kernel_size=3)

    def forward(self, x):
        xcopy = x
        blocks = []
        x = self.layer0(x)
        x0 = self.res0(x)
        x0 = self.fft0(x0)
        blocks.append(x0)

        x1 = self.layer1(x0)
        x1 = self.trans0(x1)
        x1 = self.fusion1(x1, blocks)
        x1 = self.res1(x1)
        x1 = self.fft1(x1)
        blocks.append(x1)

        x2 = self.layer2(x1)
        x2 = self.trans1(x2)
        x2 = self.fusion2(x2, blocks)
        x2 = self.res2(x2)
        x2 = self.fft2(x2)
        blocks.append(x2)

        x3 = self.layer3(x2)
        x3 = self.trans2(x3)
        x3 = self.fusion3(x3, blocks)
        x3 = self.res3(x3)
        x3 = self.fft3(x3)
        blocks.append(x3)

        x4 = self.layer4(x3)
        x4 = self.trans3(x4)
        x4 = self.fusion4(x4, blocks)
        x4 = self.res4(x4)
        x4 = self.fft4(x4)

        blocks_up = [x4]
        x_3 = self.layer_3(x4, blocks[-0 - 1])
        x_3 = self.trans3_(x_3)
        x_3 = self.res_3(x_3)
        x_3 = self.fft_3(x_3)
        x_3 = self.fusion_3(x_3, blocks_up)
        blocks_up.append(x_3)

        x_2 = self.layer_2(x_3, blocks[-1 - 1])
        x_2 = self.trans2_(x_2)
        x_2 = self.res_2(x_2)
        x_2 = self.fft_2(x_2)
        x_2 = self.fusion_2(x_2, blocks_up)
        blocks_up.append(x_2)

        x_1 = self.layer_1(x_2, blocks[-2 - 1])
        x_1 = self.trans1_(x_1)
        x_1 = self.res_1(x_1)
        x_1 = self.fft_1(x_1)
        x_1 = self.fusion_1(x_1, blocks_up)
        blocks_up.append(x_1)


        x_0 = self.layer_0(x_1, blocks[-3 - 1])
        # print("经过transform之前的Size：", x_0.size())
        x_0 = self.trans0_(x_0)
        # print("经过transform之后的Size：", x_0.size())
        x_0 = self.res_0(x_0)
        x_0 = self.fft_0(x_0)
        x_0 = self.fusion_0(x_0, blocks_up)


        x2_samfeats, stage1_output = self.sam(x_0, xcopy)

        blocks1 = []
        y = self.layer0_(xcopy)
        y = self.concat(torch.cat([y, x2_samfeats], 1))

        y0 = self.res0_(y)

        y0 = y0 + self.csff_enc0(x0) + self.csff_dec0(x_0)
        blocks1.append(y0)

        y1 = self.layer1_(y0)
        y1 = self.trans0(y1)
        y1 = self.fusion1_(y1, blocks1)
        y1 = self.res1_(y1)

        y1 = y1 + self.csff_enc1(x1) + self.csff_dec1(x_1)
        blocks1.append(y1)

        y2 = self.layer2_(y1)
        y2 = self.trans1(y2)
        y2 = self.fusion2_(y2, blocks1)
        y2 = self.res2_(y2)
        y2 = y2 + self.csff_enc2(x2) + self.csff_dec2(x_2)
        blocks1.append(y2)

        y3 = self.layer3_(y2)
        y3 = self.trans2(y3)
        y3 = self.fusion3_(y3, blocks1)
        y3 = self.res3_(y3)
        y3 = y3 + self.csff_enc3(x3) + self.csff_dec3(x_3)
        blocks1.append(y3)

        y4 = self.layer4_(y3)
        y4 = self.trans3(y4)
        y4 = self.fusion4_(y4, blocks1)
        y4 = self.res4_(y4)

        blocks1_up = [y4]
        y_3 = self.layer_3_(y4, blocks1[-0 - 1])
        y_3 = self.trans3_(y_3)
        y_3 = self.res_3_(y_3)
        y_3 = self.fusion_3_(y_3, blocks1_up)
        blocks1_up.append(y_3)

        y_2 = self.layer_2_(y_3, blocks1[-1 - 1])
        y_2 = self.trans2_(y_2)
        y_2 = self.res_2_(y_2)
        y_2 = self.fusion_2_(y_2, blocks1_up)
        blocks1_up.append(y_2)

        y_1 = self.layer_1_(y_2, blocks1[-2 - 1])
        y_1 = self.trans1_(y_1)
        y_1 = self.res_1_(y_1)
        y_1 = self.fusion_1_(y_1, blocks1_up)
        blocks1_up.append(y_1)

        y_0 = self.layer_0_(y_1, blocks1[-3 - 1])
        y_0 = self.trans0_(y_0)
        y_0 = self.res_0_(y_0)
        y_0 = self.fusion_0_(y_0, blocks1_up)

        output = self.last(y_0)
        output = torch.clamp(output, 0, 1)
        stage1_output = torch.clamp(stage1_output, 0, 1)

        return output, stage1_output