Methods: default, r1

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | ours | r1 | 64 | 32.73 | 0.8833 | 0.3705 | 0.0780 | 10.06 | 4.53e+07 |
| mbcam48 | ours | r1 | 64 | 34.29 | 0.8508 | 0.4221 | 0.0608 | 8.82 | 3.32e+07 |
| pinhole | ours | default | 64 | 35.09 | 0.9561 | 0.1744 | 0.0499 | 9.21 | 3.82e+07 |

## Frame time relative to pinhole (T4 < 2; plan v2 E1/E4 <= 1.15)

| effect | variant | method | spp | ratio |
|---|---|---|---|---|
| dof16 | ours | r1 | 64 | 1.09 |
| mbcam48 | ours | r1 | 64 | 0.96 |
