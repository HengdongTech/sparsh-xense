# Sparsh 触觉重建对比

记录时间：2026-12-11。从 4182 张验证样本里，每个任务取当前帧对比度最高的一张，再留下标准差最大的 10 张。图按原始灰度显示，没有做 105–150 的拉伸。

上一版均匀抽样的图大多标准差只有 2 左右，标记被背景相减抵消，所以看起来是灰的。这 10 张的标准差是 5.7–29.7。

整组 448 张均匀面板的重建 MSE 仍然是 Teacher `0.00021758916916171853`、Student `0.0002175559411625727`。下面每张图单独标了它自己的误差。

## 为什么很多图是灰的

那些灰图不是原始 RGB。原始帧是带黑标记点的彩色图，进模型之前被减掉了。

以 `val[39]` 为例，原始视频帧在 `xtac-umi-g1-insert-divider` 里。进训练前被收成 320×240，三通道 RGB，标记点还在。收成后的当前帧均值 156.4，标准差 23.7。文件是 `raw_rgb_slot39_current_same_geometry.png`。

![](raw_rgb_slot39_current_same_geometry.png)

训练缓存 `ssl_pairs_u8.npy` 存的是另一张图。`train_head_view_ssl.py` 对每一帧做了：

```text
(当前帧 - 该 episode 第 0 帧) / 255 + 0.5
```

第 0 帧里已经有整片标记点和底色。静止的黑点和光照被减掉，结果挤在灰度 127 附近，标准差只剩 1.84。差分后再收成 320×240，并和 3 帧之前的差分拼成 6 通道，这才是模型的输入。所以重建也是灰的：它在复原相对静止帧的变化，不是在复原那张带标记点的 RGB。

![](model_input_slot39_current_bgdiff.png)

## 重建要用 t 和 t−3

要重建出和这次训练一致的结果，需要同时给时刻 **t** 和 **t−3**。只给当前帧对不上这个权重。

模型输入是 6 通道：前 3 个是 t 的 RGB，后 3 个是 t−3 的 RGB。编码器按这 6 通道一起看，重建头也输出 6 通道，当前帧和过去帧一起画出来。`train_head_view_ssl.py` 里这对帧就是当前帧和往前第 3 帧，各自减去该 episode 第 0 帧后再收成 320×240。

只喂 t 的话通道数是 3。ViT-B/16 的第一层按 6 通道初始化，`best_teacher_backbone.safetensors` 和 `best_student_backbone.safetensors` 都不能直接用。

## 高对比样本收成 320×240 的 RGB

下面 10 张是原始视频帧只做几何收成、还没减第 0 帧的结果。每张都是 320×240、三通道 RGB。当前帧和过去帧都在 `resized_320x240/`。

### val[39587] operate-tape-measure right/0 ep394

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val39587_current_rgb320.png) | ![](resized_320x240/val39587_past_rgb320.png) |

### val[26159] check-connector-seating right/0 ep1623

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val26159_current_rgb320.png) | ![](resized_320x240/val26159_past_rgb320.png) |

### val[12390] loosen-cable-gland left/0 ep82

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val12390_current_rgb320.png) | ![](resized_320x240/val12390_past_rgb320.png) |

### val[21981] install-compression-spring-a left/0 ep280

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val21981_current_rgb320.png) | ![](resized_320x240/val21981_past_rgb320.png) |

### val[36563] install-compression-spring-b left/1 ep232

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val36563_current_rgb320.png) | ![](resized_320x240/val36563_past_rgb320.png) |

### val[30041] arrange-desk-items-a right/1 ep15

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val30041_current_rgb320.png) | ![](resized_320x240/val30041_past_rgb320.png) |

### val[19943] insert-locating-pin-a right/1 ep391

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val19943_current_rgb320.png) | ![](resized_320x240/val19943_past_rgb320.png) |

### val[34453] place-washer-with-tweezers right/1 ep604

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val34453_current_rgb320.png) | ![](resized_320x240/val34453_past_rgb320.png) |

### val[907] insert-divider right/0 ep71

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val00907_current_rgb320.png) | ![](resized_320x240/val00907_past_rgb320.png) |

### val[7193] flip-bound-document right/1 ep78

| 当前帧 | 过去帧 |
|---|---|
| ![](resized_320x240/val07193_current_rgb320.png) | ![](resized_320x240/val07193_past_rgb320.png) |

## Teacher：10 张

### val[39587] operate-tape-measure right/0 ep394

当前帧输入标准差 29.75，这张样本的重建 MSE 0.00272。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val39587_current_input.png) | ![](generation_imgs/val39587_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val39587_past_input.png) | ![](generation_imgs/val39587_past_teacher.png) |

### val[26159] check-connector-seating right/0 ep1623

当前帧输入标准差 24.56，这张样本的重建 MSE 0.00337。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val26159_current_input.png) | ![](generation_imgs/val26159_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val26159_past_input.png) | ![](generation_imgs/val26159_past_teacher.png) |

### val[12390] loosen-cable-gland left/0 ep82

当前帧输入标准差 17.15，这张样本的重建 MSE 0.00138。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val12390_current_input.png) | ![](generation_imgs/val12390_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val12390_past_input.png) | ![](generation_imgs/val12390_past_teacher.png) |

### val[21981] install-compression-spring-a left/0 ep280

当前帧输入标准差 16.91，这张样本的重建 MSE 0.00100。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val21981_current_input.png) | ![](generation_imgs/val21981_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val21981_past_input.png) | ![](generation_imgs/val21981_past_teacher.png) |

### val[36563] install-compression-spring-b left/1 ep232

当前帧输入标准差 16.27，这张样本的重建 MSE 0.00174。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val36563_current_input.png) | ![](generation_imgs/val36563_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val36563_past_input.png) | ![](generation_imgs/val36563_past_teacher.png) |

### val[30041] arrange-desk-items-a right/1 ep15

当前帧输入标准差 15.49，这张样本的重建 MSE 0.00105。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val30041_current_input.png) | ![](generation_imgs/val30041_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val30041_past_input.png) | ![](generation_imgs/val30041_past_teacher.png) |

### val[19943] insert-locating-pin-a right/1 ep391

当前帧输入标准差 15.48，这张样本的重建 MSE 0.00103。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val19943_current_input.png) | ![](generation_imgs/val19943_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val19943_past_input.png) | ![](generation_imgs/val19943_past_teacher.png) |

### val[34453] place-washer-with-tweezers right/1 ep604

当前帧输入标准差 14.26，这张样本的重建 MSE 0.00116。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val34453_current_input.png) | ![](generation_imgs/val34453_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val34453_past_input.png) | ![](generation_imgs/val34453_past_teacher.png) |

### val[907] insert-divider right/0 ep71

当前帧输入标准差 7.26，这张样本的重建 MSE 0.00049。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val00907_current_input.png) | ![](generation_imgs/val00907_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val00907_past_input.png) | ![](generation_imgs/val00907_past_teacher.png) |

### val[7193] flip-bound-document right/1 ep78

当前帧输入标准差 5.69，这张样本的重建 MSE 0.00025。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val07193_current_input.png) | ![](generation_imgs/val07193_current_teacher.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val07193_past_input.png) | ![](generation_imgs/val07193_past_teacher.png) |

## Student：10 张

### val[39587] operate-tape-measure right/0 ep394

当前帧输入标准差 29.75，这张样本的重建 MSE 0.00272。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val39587_current_input.png) | ![](generation_imgs/val39587_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val39587_past_input.png) | ![](generation_imgs/val39587_past_student.png) |

### val[26159] check-connector-seating right/0 ep1623

当前帧输入标准差 24.56，这张样本的重建 MSE 0.00336。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val26159_current_input.png) | ![](generation_imgs/val26159_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val26159_past_input.png) | ![](generation_imgs/val26159_past_student.png) |

### val[12390] loosen-cable-gland left/0 ep82

当前帧输入标准差 17.15，这张样本的重建 MSE 0.00137。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val12390_current_input.png) | ![](generation_imgs/val12390_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val12390_past_input.png) | ![](generation_imgs/val12390_past_student.png) |

### val[21981] install-compression-spring-a left/0 ep280

当前帧输入标准差 16.91，这张样本的重建 MSE 0.00100。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val21981_current_input.png) | ![](generation_imgs/val21981_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val21981_past_input.png) | ![](generation_imgs/val21981_past_student.png) |

### val[36563] install-compression-spring-b left/1 ep232

当前帧输入标准差 16.27，这张样本的重建 MSE 0.00174。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val36563_current_input.png) | ![](generation_imgs/val36563_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val36563_past_input.png) | ![](generation_imgs/val36563_past_student.png) |

### val[30041] arrange-desk-items-a right/1 ep15

当前帧输入标准差 15.49，这张样本的重建 MSE 0.00105。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val30041_current_input.png) | ![](generation_imgs/val30041_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val30041_past_input.png) | ![](generation_imgs/val30041_past_student.png) |

### val[19943] insert-locating-pin-a right/1 ep391

当前帧输入标准差 15.48，这张样本的重建 MSE 0.00103。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val19943_current_input.png) | ![](generation_imgs/val19943_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val19943_past_input.png) | ![](generation_imgs/val19943_past_student.png) |

### val[34453] place-washer-with-tweezers right/1 ep604

当前帧输入标准差 14.26，这张样本的重建 MSE 0.00116。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val34453_current_input.png) | ![](generation_imgs/val34453_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val34453_past_input.png) | ![](generation_imgs/val34453_past_student.png) |

### val[907] insert-divider right/0 ep71

当前帧输入标准差 7.26，这张样本的重建 MSE 0.00049。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val00907_current_input.png) | ![](generation_imgs/val00907_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val00907_past_input.png) | ![](generation_imgs/val00907_past_student.png) |

### val[7193] flip-bound-document right/1 ep78

当前帧输入标准差 5.69，这张样本的重建 MSE 0.00025。

**当前帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val07193_current_input.png) | ![](generation_imgs/val07193_current_student.png) |

**过去帧**

| 输入原图 | 重建 |
|---|---|
| ![](generation_imgs/val07193_past_input.png) | ![](generation_imgs/val07193_past_student.png) |
