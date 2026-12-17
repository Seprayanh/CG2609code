Methods: accum64, default, dofgs, gps_pinhole, gs_pinhole, moment, postdof, r2, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | baseline | accum64 | 64 | 45.30 | 0.9812 | 0.1655 | 0.0199 | nan | nan |
| dof16 | baseline | dofgs | 1 | 26.41 | 0.9331 | 0.2202 | 0.1362 | nan | nan |
| dof16 | baseline | gs_pinhole | 1 | 21.57 | 0.5197 | 0.5359 | 0.2054 | nan | nan |
| dof16 | baseline | postdof | 1 | 32.39 | 0.9399 | 0.2182 | 0.0869 | nan | nan |
| dof16 | ours | gps_pinhole | 64 | 21.70 | 0.5053 | 0.5671 | 0.2081 | 5.06 | 3.32e+07 |
| dof16 | ours | moment | 64 | 26.84 | 0.8314 | 0.4782 | 0.1190 | 5.13 | 2.98e+07 |
| dof16 | ours | r2 | 64 | 36.29 | 0.8934 | 0.4254 | 0.0506 | 6.47 | 3.56e+07 |
| dof16 | ours | r4 | 64 | 36.24 | 0.8921 | 0.4279 | 0.0502 | 7.37 | 3.59e+07 |
| mbcam48 | baseline | accum64 | 64 | 54.61 | 0.9978 | 0.0324 | 0.0046 | nan | nan |
| mbcam48 | baseline | dofgs | 1 | 23.02 | 0.8538 | 0.2329 | 0.1662 | nan | nan |
| mbcam48 | baseline | gs_pinhole | 1 | 18.26 | 0.4084 | 0.5576 | 0.2878 | nan | nan |
| mbcam48 | ours | gps_pinhole | 64 | 18.32 | 0.3949 | 0.5870 | 0.2886 | 5.06 | 3.32e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7696 | 0.4558 | 0.1574 | 5.06 | 2.84e+07 |
| mbcam48 | ours | r2 | 64 | 36.45 | 0.9035 | 0.3692 | 0.0496 | 6.69 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.88 | 0.8920 | 0.3835 | 0.0494 | 7.48 | 3.37e+07 |
| pinhole | ours | default | 64 | 35.71 | 0.9621 | 0.1582 | 0.0526 | 5.06 | 3.32e+07 |

## Frame time relative to pinhole (T4 < 2; plan v2 E1/E4 <= 1.15)

| effect | variant | method | spp | ratio |
|---|---|---|---|---|
| dof16 | ours | gps_pinhole | 64 | 1.00 |
| dof16 | ours | moment | 64 | 1.01 |
| dof16 | ours | r2 | 64 | 1.28 |
| dof16 | ours | r4 | 64 | 1.46 |
| mbcam48 | ours | gps_pinhole | 64 | 1.00 |
| mbcam48 | ours | moment | 64 | 1.00 |
| mbcam48 | ours | r2 | 64 | 1.32 |
| mbcam48 | ours | r4 | 64 | 1.48 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | accum64 | baseline | 64 | 1 | +0.0000 | 0.0127 | 37.93 | +0.0000 |
| dof16 | backrest | dofgs | baseline | 1 | 1 | -0.0000 | 0.1061 | 19.48 | -0.0034 |
| dof16 | backrest | gps_pinhole | ours | 64 | 1 | -0.0039 | 0.1499 | 16.48 | -0.0040 |
| dof16 | backrest | gs_pinhole | baseline | 1 | 1 | +0.0009 | 0.1516 | 16.39 | +0.0009 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0077 | 0.1210 | 18.35 | +0.0030 |
| dof16 | backrest | postdof | baseline | 1 | 1 | +0.0005 | 0.0399 | 27.98 | -0.0017 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0050 | 0.0146 | 36.69 | -0.0050 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0049 | 0.0149 | 36.56 | -0.0050 |
| dof16 | bike_frame | accum64 | baseline | 64 | 1 | +0.0000 | 0.0051 | 45.83 | +0.0000 |
| dof16 | bike_frame | dofgs | baseline | 1 | 1 | +0.0260 | 0.1055 | 19.54 | +0.0252 |
| dof16 | bike_frame | gps_pinhole | ours | 64 | 1 | -0.0025 | 0.1151 | 18.78 | -0.0027 |
| dof16 | bike_frame | gs_pinhole | baseline | 1 | 1 | +0.0001 | 0.1192 | 18.47 | +0.0001 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0450 | 0.1133 | 18.92 | +0.0442 |
| dof16 | bike_frame | postdof | baseline | 1 | 1 | +0.0102 | 0.0403 | 27.89 | +0.0097 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0028 | 0.0151 | 36.44 | -0.0029 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0027 | 0.0153 | 36.29 | -0.0029 |
| dof16 | white_object | accum64 | baseline | 64 | 1 | +0.0008 | 0.0123 | 38.20 | +0.0008 |
| dof16 | white_object | dofgs | baseline | 1 | 1 | +0.1178 | 0.2325 | 12.67 | +0.1141 |
| dof16 | white_object | gps_pinhole | ours | 64 | 1 | -0.0226 | 0.1542 | 16.24 | -0.0228 |
| dof16 | white_object | gs_pinhole | baseline | 1 | 1 | -0.0156 | 0.1537 | 16.26 | -0.0154 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.2522 | 0.3139 | 10.06 | +0.2432 |
| dof16 | white_object | postdof | baseline | 1 | 1 | +0.0214 | 0.0626 | 24.07 | +0.0189 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0083 | 0.0179 | 34.96 | -0.0086 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0081 | 0.0179 | 34.93 | -0.0084 |
| mbcam48 | backrest | accum64 | baseline | 64 | 1 | -0.0000 | 0.0021 | 53.49 | -0.0000 |
| mbcam48 | backrest | dofgs | baseline | 1 | 1 | +0.0119 | 0.1199 | 18.43 | +0.0101 |
| mbcam48 | backrest | gps_pinhole | ours | 64 | 1 | -0.0021 | 0.1440 | 16.84 | -0.0023 |
| mbcam48 | backrest | gs_pinhole | baseline | 1 | 1 | +0.0027 | 0.1451 | 16.77 | +0.0026 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0205 | 0.1310 | 17.66 | +0.0186 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0051 | 0.0147 | 36.66 | -0.0051 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0051 | 0.0159 | 36.00 | -0.0051 |
| mbcam48 | bike_frame | accum64 | baseline | 64 | 1 | +0.0000 | 0.0028 | 50.99 | +0.0000 |
| mbcam48 | bike_frame | dofgs | baseline | 1 | 1 | +0.1020 | 0.2286 | 12.82 | +0.1013 |
| mbcam48 | bike_frame | gps_pinhole | ours | 64 | 1 | -0.0005 | 0.2261 | 12.92 | -0.0006 |
| mbcam48 | bike_frame | gs_pinhole | baseline | 1 | 1 | +0.0021 | 0.2276 | 12.86 | +0.0022 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1284 | 0.2437 | 12.26 | +0.1274 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0033 | 0.0154 | 36.26 | -0.0036 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0034 | 0.0188 | 34.51 | -0.0036 |
| mbcam48 | white_object | accum64 | baseline | 64 | 1 | +0.0000 | 0.0028 | 51.15 | -0.0000 |
| mbcam48 | white_object | dofgs | baseline | 1 | 1 | +0.0521 | 0.1171 | 18.63 | +0.0498 |
| mbcam48 | white_object | gps_pinhole | ours | 64 | 1 | +0.0192 | 0.1593 | 15.96 | +0.0185 |
| mbcam48 | white_object | gs_pinhole | baseline | 1 | 1 | +0.0263 | 0.1605 | 15.89 | +0.0258 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0735 | 0.1364 | 17.30 | +0.0703 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0069 | 0.0157 | 36.09 | -0.0074 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0071 | 0.0171 | 35.34 | -0.0076 |
| pinhole | backrest | default | ours | 64 | 1 | -0.0047 | 0.0145 | 36.74 | -0.0048 |
| pinhole | bike_frame | default | ours | 64 | 1 | -0.0026 | 0.0194 | 34.24 | -0.0028 |
| pinhole | white_object | default | ours | 64 | 1 | -0.0070 | 0.0173 | 35.24 | -0.0074 |
