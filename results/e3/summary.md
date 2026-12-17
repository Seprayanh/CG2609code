Methods: dofgs, moment, r2, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | baseline | dofgs | 1 | 26.41 | 0.9331 | 0.2202 | 0.1362 | nan | nan |
| dof16 | ours | moment | 1 | 18.15 | 0.1866 | 0.8370 | 0.1995 | 5.37 | 2.98e+07 |
| dof16 | ours | moment | 4 | 22.73 | 0.3898 | 0.7255 | 0.1430 | 5.40 | 2.98e+07 |
| dof16 | ours | moment | 16 | 25.62 | 0.6478 | 0.5918 | 0.1245 | 5.38 | 2.98e+07 |
| dof16 | ours | moment | 64 | 26.85 | 0.8314 | 0.4781 | 0.1189 | 5.15 | 2.98e+07 |
| dof16 | ours | r2 | 1 | 18.61 | 0.1977 | 0.8269 | 0.2045 | 6.48 | 3.58e+07 |
| dof16 | ours | r2 | 4 | 24.73 | 0.4219 | 0.7154 | 0.1107 | 6.46 | 3.55e+07 |
| dof16 | ours | r2 | 16 | 30.79 | 0.7001 | 0.5724 | 0.0658 | 6.47 | 3.54e+07 |
| dof16 | ours | r2 | 64 | 36.28 | 0.8929 | 0.4245 | 0.0505 | 6.41 | 3.52e+07 |
| dof16 | ours | r4 | 1 | 18.60 | 0.1901 | 0.8330 | 0.1757 | 7.36 | 3.58e+07 |
| dof16 | ours | r4 | 4 | 24.77 | 0.4165 | 0.7169 | 0.0961 | 7.36 | 3.58e+07 |
| dof16 | ours | r4 | 16 | 30.73 | 0.6976 | 0.5689 | 0.0629 | 7.37 | 3.59e+07 |
| dof16 | ours | r4 | 64 | 36.23 | 0.8919 | 0.4268 | 0.0502 | 7.37 | 3.59e+07 |
| mbcam48 | ours | moment | 1 | 17.23 | 0.1683 | 0.8214 | 0.2244 | 5.08 | 2.84e+07 |
| mbcam48 | ours | moment | 4 | 20.60 | 0.3639 | 0.7147 | 0.1771 | 5.08 | 2.84e+07 |
| mbcam48 | ours | moment | 16 | 22.21 | 0.6074 | 0.5824 | 0.1621 | 5.07 | 2.84e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7697 | 0.4558 | 0.1575 | 5.07 | 2.84e+07 |
| mbcam48 | ours | r2 | 1 | 19.00 | 0.1981 | 0.8054 | 0.1803 | 6.70 | 3.37e+07 |
| mbcam48 | ours | r2 | 4 | 25.15 | 0.4380 | 0.6817 | 0.0948 | 6.71 | 3.37e+07 |
| mbcam48 | ours | r2 | 16 | 31.09 | 0.7233 | 0.5248 | 0.0609 | 6.70 | 3.37e+07 |
| mbcam48 | ours | r2 | 64 | 36.45 | 0.9036 | 0.3690 | 0.0497 | 6.70 | 3.37e+07 |
| mbcam48 | ours | r4 | 1 | 18.81 | 0.1909 | 0.8042 | 0.1626 | 7.51 | 3.37e+07 |
| mbcam48 | ours | r4 | 4 | 24.41 | 0.4075 | 0.6884 | 0.0906 | 7.50 | 3.37e+07 |
| mbcam48 | ours | r4 | 16 | 30.38 | 0.6973 | 0.5384 | 0.0606 | 7.50 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.97 | 0.8934 | 0.3812 | 0.0494 | 7.66 | 3.37e+07 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | dofgs | baseline | 1 | 1 | -0.0000 | 0.1061 | 19.48 | -0.0034 |
| dof16 | backrest | moment | ours | 1 | 1 | +0.0076 | 0.1707 | 15.35 | +0.0029 |
| dof16 | backrest | moment | ours | 4 | 1 | +0.0077 | 0.1347 | 17.41 | +0.0030 |
| dof16 | backrest | moment | ours | 16 | 1 | +0.0076 | 0.1238 | 18.15 | +0.0030 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0077 | 0.1210 | 18.34 | +0.0030 |
| dof16 | backrest | r2 | ours | 1 | 1 | -0.0054 | 0.1164 | 18.68 | -0.0049 |
| dof16 | backrest | r2 | ours | 4 | 1 | -0.0052 | 0.0626 | 24.07 | -0.0048 |
| dof16 | backrest | r2 | ours | 16 | 1 | -0.0049 | 0.0281 | 31.02 | -0.0050 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0147 | 36.63 | -0.0049 |
| dof16 | backrest | r4 | ours | 1 | 1 | -0.0038 | 0.1240 | 18.13 | -0.0040 |
| dof16 | backrest | r4 | ours | 4 | 1 | -0.0048 | 0.0581 | 24.71 | -0.0049 |
| dof16 | backrest | r4 | ours | 16 | 1 | -0.0047 | 0.0287 | 30.85 | -0.0048 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0049 | 0.0149 | 36.54 | -0.0049 |
| dof16 | bike_frame | dofgs | baseline | 1 | 1 | +0.0260 | 0.1055 | 19.54 | +0.0252 |
| dof16 | bike_frame | moment | ours | 1 | 1 | +0.0447 | 0.1712 | 15.33 | +0.0438 |
| dof16 | bike_frame | moment | ours | 4 | 1 | +0.0451 | 0.1296 | 17.75 | +0.0442 |
| dof16 | bike_frame | moment | ours | 16 | 1 | +0.0451 | 0.1168 | 18.65 | +0.0443 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0450 | 0.1132 | 18.92 | +0.0442 |
| dof16 | bike_frame | r2 | ours | 1 | 1 | -0.0025 | 0.1560 | 16.14 | -0.0026 |
| dof16 | bike_frame | r2 | ours | 4 | 1 | -0.0034 | 0.0641 | 23.86 | -0.0036 |
| dof16 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0303 | 30.37 | -0.0027 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0027 | 0.0150 | 36.46 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 1 | 1 | -0.0040 | 0.1342 | 17.45 | -0.0042 |
| dof16 | bike_frame | r4 | ours | 4 | 1 | -0.0025 | 0.0651 | 23.72 | -0.0027 |
| dof16 | bike_frame | r4 | ours | 16 | 1 | -0.0026 | 0.0310 | 30.17 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0027 | 0.0153 | 36.33 | -0.0028 |
| dof16 | white_object | dofgs | baseline | 1 | 1 | +0.1178 | 0.2325 | 12.67 | +0.1141 |
| dof16 | white_object | moment | ours | 1 | 1 | +0.2518 | 0.3522 | 9.06 | +0.2428 |
| dof16 | white_object | moment | ours | 4 | 1 | +0.2522 | 0.3239 | 9.79 | +0.2432 |
| dof16 | white_object | moment | ours | 16 | 1 | +0.2521 | 0.3157 | 10.01 | +0.2431 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.2522 | 0.3140 | 10.06 | +0.2432 |
| dof16 | white_object | r2 | ours | 1 | 1 | -0.0240 | 0.1365 | 17.30 | -0.0241 |
| dof16 | white_object | r2 | ours | 4 | 1 | -0.0125 | 0.0723 | 22.82 | -0.0127 |
| dof16 | white_object | r2 | ours | 16 | 1 | -0.0067 | 0.0322 | 29.83 | -0.0070 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0072 | 0.0174 | 35.20 | -0.0076 |
| dof16 | white_object | r4 | ours | 1 | 1 | -0.0040 | 0.1511 | 16.42 | -0.0044 |
| dof16 | white_object | r4 | ours | 4 | 1 | -0.0072 | 0.0675 | 23.42 | -0.0075 |
| dof16 | white_object | r4 | ours | 16 | 1 | -0.0069 | 0.0329 | 29.67 | -0.0072 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0081 | 0.0179 | 34.94 | -0.0085 |
| mbcam48 | backrest | moment | ours | 1 | 1 | +0.0200 | 0.1742 | 15.18 | +0.0182 |
| mbcam48 | backrest | moment | ours | 4 | 1 | +0.0205 | 0.1424 | 16.93 | +0.0186 |
| mbcam48 | backrest | moment | ours | 16 | 1 | +0.0205 | 0.1335 | 17.49 | +0.0186 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0205 | 0.1310 | 17.66 | +0.0186 |
| mbcam48 | backrest | r2 | ours | 1 | 1 | -0.0055 | 0.1013 | 19.89 | -0.0054 |
| mbcam48 | backrest | r2 | ours | 4 | 1 | -0.0052 | 0.0487 | 26.24 | -0.0052 |
| mbcam48 | backrest | r2 | ours | 16 | 1 | -0.0051 | 0.0251 | 31.99 | -0.0051 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0051 | 0.0147 | 36.67 | -0.0051 |
| mbcam48 | backrest | r4 | ours | 1 | 1 | -0.0053 | 0.1033 | 19.72 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 4 | 1 | -0.0052 | 0.0589 | 24.59 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 16 | 1 | -0.0050 | 0.0283 | 30.96 | -0.0051 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0051 | 0.0157 | 36.08 | -0.0051 |
| mbcam48 | bike_frame | moment | ours | 1 | 1 | +0.1280 | 0.2781 | 11.12 | +0.1270 |
| mbcam48 | bike_frame | moment | ours | 4 | 1 | +0.1282 | 0.2522 | 11.97 | +0.1272 |
| mbcam48 | bike_frame | moment | ours | 16 | 1 | +0.1284 | 0.2455 | 12.20 | +0.1275 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1284 | 0.2436 | 12.26 | +0.1275 |
| mbcam48 | bike_frame | r2 | ours | 1 | 1 | -0.0035 | 0.1263 | 17.97 | -0.0038 |
| mbcam48 | bike_frame | r2 | ours | 4 | 1 | -0.0035 | 0.0604 | 24.37 | -0.0038 |
| mbcam48 | bike_frame | r2 | ours | 16 | 1 | -0.0033 | 0.0294 | 30.64 | -0.0035 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0033 | 0.0154 | 36.25 | -0.0036 |
| mbcam48 | bike_frame | r4 | ours | 1 | 1 | -0.0033 | 0.1382 | 17.19 | -0.0036 |
| mbcam48 | bike_frame | r4 | ours | 4 | 1 | -0.0033 | 0.0717 | 22.89 | -0.0036 |
| mbcam48 | bike_frame | r4 | ours | 16 | 1 | -0.0035 | 0.0363 | 28.79 | -0.0037 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0033 | 0.0181 | 34.85 | -0.0036 |
| mbcam48 | white_object | moment | ours | 1 | 1 | +0.0739 | 0.1971 | 14.11 | +0.0706 |
| mbcam48 | white_object | moment | ours | 4 | 1 | +0.0736 | 0.1531 | 16.30 | +0.0703 |
| mbcam48 | white_object | moment | ours | 16 | 1 | +0.0737 | 0.1401 | 17.07 | +0.0705 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0735 | 0.1365 | 17.30 | +0.0703 |
| mbcam48 | white_object | r2 | ours | 1 | 1 | -0.0109 | 0.1182 | 18.55 | -0.0115 |
| mbcam48 | white_object | r2 | ours | 4 | 1 | -0.0076 | 0.0564 | 24.97 | -0.0080 |
| mbcam48 | white_object | r2 | ours | 16 | 1 | -0.0068 | 0.0285 | 30.91 | -0.0073 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0070 | 0.0157 | 36.09 | -0.0075 |
| mbcam48 | white_object | r4 | ours | 1 | 1 | -0.0070 | 0.1197 | 18.44 | -0.0075 |
| mbcam48 | white_object | r4 | ours | 4 | 1 | -0.0072 | 0.0667 | 23.52 | -0.0077 |
| mbcam48 | white_object | r4 | ours | 16 | 1 | -0.0065 | 0.0317 | 29.97 | -0.0069 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0069 | 0.0170 | 35.37 | -0.0074 |
