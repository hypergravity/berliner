"""
如果在网络训练时把误差作为第二个channel加入(batch_size, npix, 2)，然后作为随机噪声加到光谱/星等上，
网络以有误差的数据做训练(batch_size, npix, 1)，预测时输出为(batch_size, nlabel, 2),
然后再构造一个网络从(batch_size, nlabel, 2) -> (batch_size, npix, 2),
这样就可以处理误差、缺失值，并且encoder decoder之间自洽，但是不能再使用CNN（？好像可以）
缺失值
loss = 预测误差+循环误差

像处理RGB一样处理观测值和误差

spec
|-\
|-- | - \
|-/      \
          | - || (参数)和(log误差) - | - 
         /   
|-  | - / 
mag


f = x**2.35

0.0: f = 0.0**2.35=0
0.5: f = 0.5**2.35=0.19
1.0: f = 1.0**2.35=1

f -> (2x)**2.35

"""
