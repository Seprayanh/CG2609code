Methods: dofgs, moment, r2, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | baseline | dofgs | 1 | 26.38 | 0.9326 | 0.2210 | 0.1367 | nan | nan |
| dof16 | ours | moment | 1 | 18.16 | 0.1868 | 0.8372 | 0.1997 | 5.34 | 2.93e+07 |
| dof16 | ours | moment | 4 | 22.73 | 0.3902 | 0.7252 | 0.1429 | 5.34 | 2.93e+07 |
| dof16 | ours | moment | 16 | 25.62 | 0.6482 | 0.5919 | 0.1244 | 5.34 | 2.93e+07 |
| dof16 | ours | moment | 64 | 26.84 | 0.8316 | 0.4775 | 0.1188 | 5.62 | 2.93e+07 |
| dof16 | ours | r2 | 1 | 18.61 | 0.1978 | 0.8266 | 0.2040 | 9.40 | 3.51e+07 |
| dof16 | ours | r2 | 4 | 24.72 | 0.4219 | 0.7160 | 0.1112 | 9.43 | 3.48e+07 |
| dof16 | ours | r2 | 16 | 30.77 | 0.7006 | 0.5711 | 0.0664 | 9.31 | 3.47e+07 |
| dof16 | ours | r2 | 64 | 36.21 | 0.8930 | 0.4246 | 0.0514 | 9.27 | 3.46e+07 |
| dof16 | ours | r4 | 1 | 18.60 | 0.1904 | 0.8318 | 0.1758 | 13.10 | 3.5e+07 |
| dof16 | ours | r4 | 4 | 24.78 | 0.4170 | 0.7150 | 0.0964 | 13.08 | 3.5e+07 |
| dof16 | ours | r4 | 16 | 30.71 | 0.6972 | 0.5694 | 0.0638 | 13.11 | 3.52e+07 |
| dof16 | ours | r4 | 64 | 36.16 | 0.8917 | 0.4269 | 0.0512 | 13.01 | 3.52e+07 |
| mbcam48 | ours | moment | 1 | 17.23 | 0.1680 | 0.8217 | 0.2250 | 5.06 | 2.84e+07 |
| mbcam48 | ours | moment | 4 | 20.59 | 0.3635 | 0.7149 | 0.1777 | 5.07 | 2.84e+07 |
| mbcam48 | ours | moment | 16 | 22.21 | 0.6068 | 0.5829 | 0.1623 | 5.07 | 2.84e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7694 | 0.4560 | 0.1577 | 5.07 | 2.84e+07 |
| mbcam48 | ours | r2 | 1 | 18.99 | 0.1976 | 0.8060 | 0.1810 | 8.14 | 3.37e+07 |
| mbcam48 | ours | r2 | 4 | 25.14 | 0.4371 | 0.6822 | 0.0951 | 8.14 | 3.37e+07 |
| mbcam48 | ours | r2 | 16 | 31.08 | 0.7226 | 0.5250 | 0.0607 | 8.13 | 3.37e+07 |
| mbcam48 | ours | r2 | 64 | 36.46 | 0.9033 | 0.3698 | 0.0489 | 8.13 | 3.37e+07 |
| mbcam48 | ours | r4 | 1 | 18.80 | 0.1906 | 0.8043 | 0.1633 | 10.88 | 3.37e+07 |
| mbcam48 | ours | r4 | 4 | 24.40 | 0.4069 | 0.6889 | 0.0910 | 10.89 | 3.37e+07 |
| mbcam48 | ours | r4 | 16 | 30.38 | 0.6966 | 0.5390 | 0.0604 | 10.91 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.97 | 0.8931 | 0.3811 | 0.0487 | 10.90 | 3.37e+07 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | dofgs | baseline | 1 | 1 | -0.0010 | 0.1076 | 19.36 | -0.0046 |
| dof16 | backrest | moment | ours | 1 | 1 | +0.0080 | 0.1700 | 15.39 | +0.0034 |
| dof16 | backrest | moment | ours | 4 | 1 | +0.0084 | 0.1345 | 17.42 | +0.0038 |
| dof16 | backrest | moment | ours | 16 | 1 | +0.0083 | 0.1239 | 18.14 | +0.0036 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0082 | 0.1211 | 18.33 | +0.0036 |
| dof16 | backrest | r2 | ours | 1 | 1 | -0.0060 | 0.1143 | 18.84 | -0.0055 |
| dof16 | backrest | r2 | ours | 4 | 1 | -0.0059 | 0.0638 | 23.90 | -0.0056 |
| dof16 | backrest | r2 | ours | 16 | 1 | -0.0059 | 0.0296 | 30.57 | -0.0060 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0059 | 0.0169 | 35.42 | -0.0061 |
| dof16 | backrest | r4 | ours | 1 | 1 | -0.0053 | 0.1226 | 18.23 | -0.0055 |
| dof16 | backrest | r4 | ours | 4 | 1 | -0.0059 | 0.0581 | 24.72 | -0.0060 |
| dof16 | backrest | r4 | ours | 16 | 1 | -0.0058 | 0.0301 | 30.43 | -0.0059 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0059 | 0.0175 | 35.14 | -0.0060 |
| dof16 | bike_frame | dofgs | baseline | 1 | 1 | +0.0262 | 0.1055 | 19.54 | +0.0254 |
| dof16 | bike_frame | moment | ours | 1 | 1 | +0.0445 | 0.1709 | 15.35 | +0.0436 |
| dof16 | bike_frame | moment | ours | 4 | 1 | +0.0450 | 0.1294 | 17.76 | +0.0442 |
| dof16 | bike_frame | moment | ours | 16 | 1 | +0.0451 | 0.1167 | 18.66 | +0.0443 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0451 | 0.1132 | 18.92 | +0.0443 |
| dof16 | bike_frame | r2 | ours | 1 | 1 | -0.0021 | 0.1565 | 16.11 | -0.0022 |
| dof16 | bike_frame | r2 | ours | 4 | 1 | -0.0029 | 0.0643 | 23.84 | -0.0031 |
| dof16 | bike_frame | r2 | ours | 16 | 1 | -0.0025 | 0.0304 | 30.35 | -0.0026 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0151 | 36.45 | -0.0027 |
| dof16 | bike_frame | r4 | ours | 1 | 1 | -0.0033 | 0.1345 | 17.43 | -0.0035 |
| dof16 | bike_frame | r4 | ours | 4 | 1 | -0.0024 | 0.0650 | 23.75 | -0.0026 |
| dof16 | bike_frame | r4 | ours | 16 | 1 | -0.0026 | 0.0311 | 30.15 | -0.0027 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0152 | 36.34 | -0.0027 |
| dof16 | white_object | dofgs | baseline | 1 | 1 | +0.1178 | 0.2325 | 12.67 | +0.1142 |
| dof16 | white_object | moment | ours | 1 | 1 | +0.2522 | 0.3522 | 9.07 | +0.2431 |
| dof16 | white_object | moment | ours | 4 | 1 | +0.2527 | 0.3243 | 9.78 | +0.2437 |
| dof16 | white_object | moment | ours | 16 | 1 | +0.2528 | 0.3162 | 10.00 | +0.2438 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.2528 | 0.3142 | 10.06 | +0.2438 |
| dof16 | white_object | r2 | ours | 1 | 1 | -0.0239 | 0.1362 | 17.32 | -0.0240 |
| dof16 | white_object | r2 | ours | 4 | 1 | -0.0132 | 0.0726 | 22.78 | -0.0135 |
| dof16 | white_object | r2 | ours | 16 | 1 | -0.0071 | 0.0324 | 29.79 | -0.0074 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0073 | 0.0174 | 35.19 | -0.0076 |
| dof16 | white_object | r4 | ours | 1 | 1 | -0.0051 | 0.1511 | 16.42 | -0.0057 |
| dof16 | white_object | r4 | ours | 4 | 1 | -0.0069 | 0.0674 | 23.42 | -0.0072 |
| dof16 | white_object | r4 | ours | 16 | 1 | -0.0070 | 0.0329 | 29.66 | -0.0073 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0080 | 0.0180 | 34.92 | -0.0083 |
| mbcam48 | backrest | moment | ours | 1 | 1 | +0.0199 | 0.1736 | 15.21 | +0.0180 |
| mbcam48 | backrest | moment | ours | 4 | 1 | +0.0201 | 0.1424 | 16.93 | +0.0182 |
| mbcam48 | backrest | moment | ours | 16 | 1 | +0.0201 | 0.1334 | 17.50 | +0.0182 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0202 | 0.1310 | 17.66 | +0.0183 |
| mbcam48 | backrest | r2 | ours | 1 | 1 | -0.0056 | 0.1012 | 19.90 | -0.0056 |
| mbcam48 | backrest | r2 | ours | 4 | 1 | -0.0054 | 0.0487 | 26.25 | -0.0054 |
| mbcam48 | backrest | r2 | ours | 16 | 1 | -0.0053 | 0.0251 | 31.99 | -0.0053 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0053 | 0.0147 | 36.68 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 1 | 1 | -0.0054 | 0.1030 | 19.74 | -0.0055 |
| mbcam48 | backrest | r4 | ours | 4 | 1 | -0.0054 | 0.0588 | 24.61 | -0.0055 |
| mbcam48 | backrest | r4 | ours | 16 | 1 | -0.0052 | 0.0282 | 30.98 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0052 | 0.0157 | 36.09 | -0.0053 |
| mbcam48 | bike_frame | moment | ours | 1 | 1 | +0.1284 | 0.2781 | 11.12 | +0.1274 |
| mbcam48 | bike_frame | moment | ours | 4 | 1 | +0.1290 | 0.2526 | 11.95 | +0.1280 |
| mbcam48 | bike_frame | moment | ours | 16 | 1 | +0.1290 | 0.2456 | 12.19 | +0.1281 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1291 | 0.2438 | 12.26 | +0.1281 |
| mbcam48 | bike_frame | r2 | ours | 1 | 1 | -0.0028 | 0.1266 | 17.95 | -0.0030 |
| mbcam48 | bike_frame | r2 | ours | 4 | 1 | -0.0029 | 0.0608 | 24.33 | -0.0031 |
| mbcam48 | bike_frame | r2 | ours | 16 | 1 | -0.0025 | 0.0294 | 30.62 | -0.0028 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0153 | 36.28 | -0.0028 |
| mbcam48 | bike_frame | r4 | ours | 1 | 1 | -0.0028 | 0.1383 | 17.18 | -0.0030 |
| mbcam48 | bike_frame | r4 | ours | 4 | 1 | -0.0026 | 0.0717 | 22.89 | -0.0029 |
| mbcam48 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0364 | 28.77 | -0.0029 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0180 | 34.89 | -0.0028 |
| mbcam48 | white_object | moment | ours | 1 | 1 | +0.0726 | 0.1950 | 14.20 | +0.0692 |
| mbcam48 | white_object | moment | ours | 4 | 1 | +0.0723 | 0.1521 | 16.36 | +0.0689 |
| mbcam48 | white_object | moment | ours | 16 | 1 | +0.0728 | 0.1398 | 17.09 | +0.0694 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0727 | 0.1361 | 17.32 | +0.0693 |
| mbcam48 | white_object | r2 | ours | 1 | 1 | -0.0118 | 0.1178 | 18.57 | -0.0125 |
| mbcam48 | white_object | r2 | ours | 4 | 1 | -0.0082 | 0.0564 | 24.97 | -0.0088 |
| mbcam48 | white_object | r2 | ours | 16 | 1 | -0.0074 | 0.0285 | 30.90 | -0.0080 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0076 | 0.0159 | 35.99 | -0.0082 |
| mbcam48 | white_object | r4 | ours | 1 | 1 | -0.0072 | 0.1199 | 18.43 | -0.0078 |
| mbcam48 | white_object | r4 | ours | 4 | 1 | -0.0078 | 0.0665 | 23.55 | -0.0085 |
| mbcam48 | white_object | r4 | ours | 16 | 1 | -0.0071 | 0.0317 | 29.99 | -0.0077 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0075 | 0.0173 | 35.24 | -0.0082 |
