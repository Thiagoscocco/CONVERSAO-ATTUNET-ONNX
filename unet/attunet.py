import random
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

seed = 42
random.seed(seed)                          
np.random.seed(seed)                      
torch.manual_seed(seed)                    
torch.cuda.manual_seed(seed)               
torch.cuda.manual_seed_all(seed)           
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False




class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        reduced_planes = max(in_planes // ratio, 1) # Garante pelo menos 1 canal
        
        self.fc1 = nn.Conv2d(in_planes, reduced_planes, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(reduced_planes, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()


    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out

        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()


    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x_cat = torch.cat([avg_out, max_out], dim=1)
        
        out = self.conv1(x_cat)

        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)


    def forward(self, X):
        X = X * self.ca(X)
        X = X * self.sa(X)

        return X
    

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, mid_ch=None, dropout_rate=0.0):
        super().__init__()
        if not mid_ch:
            mid_ch = out_ch
            
        layers = [
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True)
        ]
        
        if dropout_rate > 0:
            layers.append(nn.Dropout2d(p=dropout_rate))
            
        layers.extend([
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        ])
        
        self.double_conv = nn.Sequential(*layers)
        self.attention = CBAM(out_ch)


    def forward(self, x):
        x = self.double_conv(x)
        x = self.attention(x) # Pondera os canais e pixels gerados
        return x



class Down(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_rate=0.0):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, dropout_rate=dropout_rate)
        )


    def forward(self, x):
        return self.pool_conv(x)



class Up(nn.Module):
    def __init__(self, in_ch, out_ch, bilinear=True, dropout_rate=0.0):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, mid_ch=in_ch // 2, dropout_rate=dropout_rate)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, dropout_rate=dropout_rate)


    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)



class OutConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=1)

    def forward(self, x):
        return self.conv(x)



class UNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1, bilinear=True, base_c=64, dropout_rate=0.2):
        super().__init__()
        self.inc = DoubleConv(n_channels, base_c, dropout_rate=dropout_rate/2)
        
        self.down1 = Down(base_c, base_c * 2, dropout_rate=dropout_rate)
        self.down2 = Down(base_c * 2, base_c * 4, dropout_rate=dropout_rate)
        self.down3 = Down(base_c * 4, base_c * 8, dropout_rate=dropout_rate)
        
        factor = 2 if bilinear else 1
        self.down4 = Down(base_c * 8, base_c * 16 // factor, dropout_rate=dropout_rate)

        self.up1 = Up(base_c * 16, base_c * 8 // factor, bilinear, dropout_rate=dropout_rate)
        self.up2 = Up(base_c * 8, base_c * 4 // factor, bilinear, dropout_rate=dropout_rate)
        self.up3 = Up(base_c * 4, base_c * 2 // factor, bilinear, dropout_rate=dropout_rate)
        self.up4 = Up(base_c * 2, base_c, bilinear, dropout_rate=dropout_rate/2)
        
        self.outc = OutConv(base_c, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4) 

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)

        output = self.outc(x)

        return output
