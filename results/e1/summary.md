Methods: default, moment, r1, r2, r2_ld, r4

## Mean over cameras

| effect | variant | method | spp | PSNR | SSIM | LPIPS | FLIP | GPU ms | points |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | ours | moment | 1 | 18.15 | 0.1868 | 0.8370 | 0.1996 | 5.12 | 2.93e+07 |
| dof16 | ours | moment | 4 | 22.73 | 0.3904 | 0.7246 | 0.1429 | 5.13 | 2.93e+07 |
| dof16 | ours | moment | 16 | 25.61 | 0.6484 | 0.5911 | 0.1244 | 5.43 | 2.93e+07 |
| dof16 | ours | moment | 64 | 26.84 | 0.8316 | 0.4779 | 0.1188 | 5.31 | 2.93e+07 |
| dof16 | ours | r1 | 1 | 17.45 | 0.1933 | 0.8109 | 0.2473 | 4.88 | 3.35e+07 |
| dof16 | ours | r1 | 4 | 22.45 | 0.3792 | 0.7111 | 0.1717 | 4.92 | 3.4e+07 |
| dof16 | ours | r1 | 16 | 28.71 | 0.6507 | 0.5797 | 0.1023 | 4.93 | 3.42e+07 |
| dof16 | ours | r1 | 64 | 34.37 | 0.8658 | 0.4402 | 0.0685 | 5.51 | 3.4e+07 |
| dof16 | ours | r2 | 1 | 18.64 | 0.2004 | 0.8231 | 0.2045 | 9.22 | 3.42e+07 |
| dof16 | ours | r2 | 4 | 24.76 | 0.4221 | 0.7156 | 0.1095 | 9.47 | 3.49e+07 |
| dof16 | ours | r2 | 16 | 30.55 | 0.6967 | 0.5686 | 0.0723 | 9.40 | 3.48e+07 |
| dof16 | ours | r2 | 64 | 35.77 | 0.8878 | 0.4279 | 0.0560 | 9.37 | 3.47e+07 |
| dof16 | ours | r2_ld | 1 | 18.52 | 0.1975 | 0.8276 | 0.2079 | 9.17 | 3.43e+07 |
| dof16 | ours | r2_ld | 4 | 24.73 | 0.4223 | 0.7141 | 0.1089 | 9.38 | 3.46e+07 |
| dof16 | ours | r2_ld | 16 | 30.78 | 0.7022 | 0.5701 | 0.0665 | 10.12 | 3.47e+07 |
| dof16 | ours | r2_ld | 64 | 36.16 | 0.8924 | 0.4254 | 0.0519 | 9.37 | 3.48e+07 |
| dof16 | ours | r4 | 1 | 18.56 | 0.1887 | 0.8339 | 0.1747 | 12.94 | 3.51e+07 |
| dof16 | ours | r4 | 4 | 24.53 | 0.4077 | 0.7238 | 0.0974 | 13.06 | 3.52e+07 |
| dof16 | ours | r4 | 16 | 29.96 | 0.6726 | 0.5905 | 0.0653 | 13.05 | 3.52e+07 |
| dof16 | ours | r4 | 64 | 35.47 | 0.8776 | 0.4445 | 0.0515 | 13.02 | 3.52e+07 |
| dof4 | ours | moment | 1 | 18.96 | 0.3020 | 0.7111 | 0.1742 | 5.01 | 3.08e+07 |
| dof4 | ours | moment | 4 | 24.35 | 0.5511 | 0.5858 | 0.1095 | 5.00 | 3.08e+07 |
| dof4 | ours | moment | 16 | 28.81 | 0.7823 | 0.4653 | 0.0850 | 4.99 | 3.08e+07 |
| dof4 | ours | moment | 64 | 31.64 | 0.9068 | 0.3345 | 0.0768 | 5.47 | 3.08e+07 |
| dof4 | ours | r1 | 1 | 18.19 | 0.2808 | 0.6916 | 0.2090 | 4.88 | 3.34e+07 |
| dof4 | ours | r1 | 4 | 24.46 | 0.5381 | 0.5779 | 0.1108 | 4.88 | 3.34e+07 |
| dof4 | ours | r1 | 16 | 30.31 | 0.7890 | 0.4502 | 0.0734 | 4.87 | 3.34e+07 |
| dof4 | ours | r1 | 64 | 35.43 | 0.9256 | 0.3112 | 0.0565 | 4.88 | 3.34e+07 |
| dof4 | ours | r2 | 1 | 18.78 | 0.2947 | 0.6994 | 0.1872 | 9.13 | 3.36e+07 |
| dof4 | ours | r2 | 4 | 24.85 | 0.5524 | 0.5882 | 0.1026 | 9.11 | 3.36e+07 |
| dof4 | ours | r2 | 16 | 30.68 | 0.8009 | 0.4572 | 0.0669 | 9.05 | 3.35e+07 |
| dof4 | ours | r2 | 64 | 35.99 | 0.9342 | 0.3200 | 0.0529 | 9.06 | 3.35e+07 |
| dof4 | ours | r2_ld | 1 | 19.09 | 0.3066 | 0.6993 | 0.1746 | 8.98 | 3.36e+07 |
| dof4 | ours | r2_ld | 4 | 24.93 | 0.5550 | 0.5884 | 0.0988 | 9.11 | 3.36e+07 |
| dof4 | ours | r2_ld | 16 | 30.79 | 0.8039 | 0.4591 | 0.0647 | 9.06 | 3.35e+07 |
| dof4 | ours | r2_ld | 64 | 36.20 | 0.9369 | 0.3197 | 0.0511 | 9.11 | 3.35e+07 |
| dof4 | ours | r4 | 1 | 18.74 | 0.2901 | 0.7100 | 0.1743 | 12.95 | 3.36e+07 |
| dof4 | ours | r4 | 4 | 24.72 | 0.5472 | 0.5902 | 0.0973 | 12.86 | 3.36e+07 |
| dof4 | ours | r4 | 16 | 30.50 | 0.7919 | 0.4692 | 0.0646 | 14.12 | 3.36e+07 |
| dof4 | ours | r4 | 64 | 35.75 | 0.9299 | 0.3343 | 0.0515 | 12.75 | 3.36e+07 |
| dof8 | ours | moment | 1 | 18.62 | 0.2395 | 0.7802 | 0.1849 | 5.02 | 3.02e+07 |
| dof8 | ours | moment | 4 | 23.67 | 0.4664 | 0.6556 | 0.1235 | 5.02 | 3.02e+07 |
| dof8 | ours | moment | 16 | 27.40 | 0.7143 | 0.5290 | 0.1018 | 5.03 | 3.02e+07 |
| dof8 | ours | moment | 64 | 29.32 | 0.8695 | 0.4242 | 0.0949 | 5.02 | 3.02e+07 |
| dof8 | ours | r1 | 1 | 17.53 | 0.2191 | 0.7602 | 0.2402 | 4.90 | 3.38e+07 |
| dof8 | ours | r1 | 4 | 23.46 | 0.4483 | 0.6467 | 0.1409 | 4.89 | 3.35e+07 |
| dof8 | ours | r1 | 16 | 29.78 | 0.7220 | 0.5100 | 0.0830 | 4.89 | 3.36e+07 |
| dof8 | ours | r1 | 64 | 35.10 | 0.8964 | 0.3834 | 0.0608 | 5.10 | 3.36e+07 |
| dof8 | ours | r2 | 1 | 18.91 | 0.2470 | 0.7708 | 0.1841 | 9.11 | 3.37e+07 |
| dof8 | ours | r2 | 4 | 24.77 | 0.4869 | 0.6421 | 0.1075 | 9.25 | 3.39e+07 |
| dof8 | ours | r2 | 16 | 30.44 | 0.7441 | 0.5095 | 0.0737 | 9.56 | 3.4e+07 |
| dof8 | ours | r2 | 64 | 36.06 | 0.9123 | 0.3823 | 0.0524 | 9.15 | 3.39e+07 |
| dof8 | ours | r2_ld | 1 | 18.93 | 0.2451 | 0.7731 | 0.1857 | 9.13 | 3.41e+07 |
| dof8 | ours | r2_ld | 4 | 24.97 | 0.4872 | 0.6552 | 0.1003 | 9.14 | 3.39e+07 |
| dof8 | ours | r2_ld | 16 | 30.93 | 0.7543 | 0.5131 | 0.0635 | 9.90 | 3.39e+07 |
| dof8 | ours | r2_ld | 64 | 36.31 | 0.9153 | 0.3863 | 0.0505 | 9.14 | 3.39e+07 |
| dof8 | ours | r4 | 1 | 18.64 | 0.2336 | 0.7782 | 0.1733 | 12.79 | 3.41e+07 |
| dof8 | ours | r4 | 4 | 24.64 | 0.4745 | 0.6571 | 0.0982 | 12.78 | 3.41e+07 |
| dof8 | ours | r4 | 16 | 30.42 | 0.7375 | 0.5223 | 0.0636 | 12.75 | 3.41e+07 |
| dof8 | ours | r4 | 64 | 35.73 | 0.9064 | 0.3946 | 0.0510 | 12.75 | 3.41e+07 |
| mbcam16 | ours | moment | 1 | 18.32 | 0.2435 | 0.7530 | 0.1942 | 4.98 | 2.99e+07 |
| mbcam16 | ours | moment | 4 | 22.74 | 0.4767 | 0.6314 | 0.1385 | 4.97 | 2.99e+07 |
| mbcam16 | ours | moment | 16 | 25.43 | 0.7122 | 0.4923 | 0.1194 | 4.97 | 2.99e+07 |
| mbcam16 | ours | moment | 64 | 26.52 | 0.8438 | 0.3652 | 0.1133 | 5.28 | 2.99e+07 |
| mbcam16 | ours | r1 | 1 | 17.31 | 0.2242 | 0.7320 | 0.2461 | 4.94 | 3.34e+07 |
| mbcam16 | ours | r1 | 4 | 23.10 | 0.4697 | 0.6148 | 0.1477 | 4.95 | 3.34e+07 |
| mbcam16 | ours | r1 | 16 | 29.34 | 0.7544 | 0.4599 | 0.0886 | 4.94 | 3.34e+07 |
| mbcam16 | ours | r1 | 64 | 35.06 | 0.9173 | 0.3167 | 0.0616 | 4.95 | 3.34e+07 |
| mbcam16 | ours | r2 | 1 | 19.23 | 0.2693 | 0.7415 | 0.1659 | 8.21 | 3.34e+07 |
| mbcam16 | ours | r2 | 4 | 25.15 | 0.5276 | 0.6123 | 0.0931 | 8.17 | 3.34e+07 |
| mbcam16 | ours | r2 | 16 | 30.88 | 0.7842 | 0.4618 | 0.0638 | 8.17 | 3.34e+07 |
| mbcam16 | ours | r2 | 64 | 36.27 | 0.9291 | 0.3101 | 0.0508 | 8.18 | 3.34e+07 |
| mbcam16 | ours | r2_ld | 1 | 19.25 | 0.2696 | 0.7425 | 0.1658 | 8.07 | 3.34e+07 |
| mbcam16 | ours | r2_ld | 4 | 25.27 | 0.5327 | 0.6117 | 0.0900 | 8.09 | 3.34e+07 |
| mbcam16 | ours | r2_ld | 16 | 31.09 | 0.7898 | 0.4589 | 0.0609 | 8.09 | 3.34e+07 |
| mbcam16 | ours | r2_ld | 64 | 36.39 | 0.9307 | 0.3104 | 0.0500 | 8.09 | 3.34e+07 |
| mbcam16 | ours | r4 | 1 | 18.80 | 0.2536 | 0.7409 | 0.1659 | 11.11 | 3.34e+07 |
| mbcam16 | ours | r4 | 4 | 24.88 | 0.5174 | 0.6163 | 0.0914 | 11.02 | 3.34e+07 |
| mbcam16 | ours | r4 | 16 | 30.67 | 0.7773 | 0.4692 | 0.0616 | 11.03 | 3.34e+07 |
| mbcam16 | ours | r4 | 64 | 36.05 | 0.9261 | 0.3213 | 0.0501 | 11.02 | 3.34e+07 |
| mbcam48 | ours | moment | 1 | 17.23 | 0.1680 | 0.8219 | 0.2251 | 5.10 | 2.84e+07 |
| mbcam48 | ours | moment | 4 | 20.59 | 0.3635 | 0.7153 | 0.1775 | 5.08 | 2.84e+07 |
| mbcam48 | ours | moment | 16 | 22.21 | 0.6066 | 0.5835 | 0.1624 | 5.08 | 2.84e+07 |
| mbcam48 | ours | moment | 64 | 22.76 | 0.7693 | 0.4560 | 0.1577 | 5.40 | 2.84e+07 |
| mbcam48 | ours | r1 | 1 | 16.69 | 0.1737 | 0.7952 | 0.2776 | 4.96 | 3.37e+07 |
| mbcam48 | ours | r1 | 4 | 22.27 | 0.3702 | 0.7020 | 0.1791 | 4.96 | 3.37e+07 |
| mbcam48 | ours | r1 | 16 | 28.36 | 0.6602 | 0.5505 | 0.1093 | 4.96 | 3.37e+07 |
| mbcam48 | ours | r1 | 64 | 33.90 | 0.8715 | 0.3938 | 0.0720 | 4.96 | 3.37e+07 |
| mbcam48 | ours | r2 | 1 | 18.95 | 0.1976 | 0.8055 | 0.1831 | 8.30 | 3.37e+07 |
| mbcam48 | ours | r2 | 4 | 24.51 | 0.4185 | 0.6936 | 0.1149 | 8.33 | 3.37e+07 |
| mbcam48 | ours | r2 | 16 | 30.65 | 0.7105 | 0.5355 | 0.0701 | 8.28 | 3.37e+07 |
| mbcam48 | ours | r2 | 64 | 36.09 | 0.8974 | 0.3747 | 0.0527 | 8.28 | 3.37e+07 |
| mbcam48 | ours | r2_ld | 1 | 18.96 | 0.1969 | 0.8049 | 0.1828 | 8.15 | 3.37e+07 |
| mbcam48 | ours | r2_ld | 4 | 25.13 | 0.4361 | 0.6835 | 0.0955 | 8.16 | 3.37e+07 |
| mbcam48 | ours | r2_ld | 16 | 31.08 | 0.7224 | 0.5248 | 0.0608 | 8.14 | 3.37e+07 |
| mbcam48 | ours | r2_ld | 64 | 36.47 | 0.9034 | 0.3687 | 0.0488 | 8.14 | 3.37e+07 |
| mbcam48 | ours | r4 | 1 | 18.58 | 0.1858 | 0.8068 | 0.1663 | 11.13 | 3.37e+07 |
| mbcam48 | ours | r4 | 4 | 24.46 | 0.4098 | 0.6912 | 0.0920 | 11.15 | 3.37e+07 |
| mbcam48 | ours | r4 | 16 | 30.45 | 0.6986 | 0.5396 | 0.0612 | 12.05 | 3.37e+07 |
| mbcam48 | ours | r4 | 64 | 35.81 | 0.8901 | 0.3851 | 0.0488 | 11.12 | 3.37e+07 |
| mbobj32 | ours | moment | 1 | 19.34 | 0.4277 | 0.6071 | 0.1596 | 5.05 | 3.29e+07 |
| mbobj32 | ours | moment | 4 | 24.93 | 0.6899 | 0.4703 | 0.0937 | 5.05 | 3.29e+07 |
| mbobj32 | ours | moment | 16 | 29.80 | 0.8739 | 0.3109 | 0.0676 | 5.06 | 3.29e+07 |
| mbobj32 | ours | moment | 64 | 33.24 | 0.9547 | 0.1673 | 0.0583 | 5.05 | 3.29e+07 |
| mbobj32 | ours | r1 | 1 | 19.31 | 0.4285 | 0.6060 | 0.1610 | 4.87 | 3.32e+07 |
| mbobj32 | ours | r1 | 4 | 25.19 | 0.6916 | 0.4685 | 0.0919 | 4.88 | 3.32e+07 |
| mbobj32 | ours | r1 | 16 | 30.79 | 0.8775 | 0.3088 | 0.0638 | 4.87 | 3.32e+07 |
| mbobj32 | ours | r1 | 64 | 35.61 | 0.9601 | 0.1630 | 0.0534 | 4.87 | 3.32e+07 |
| mbobj32 | ours | r2 | 1 | 19.46 | 0.4302 | 0.6051 | 0.1575 | 5.79 | 3.32e+07 |
| mbobj32 | ours | r2 | 4 | 25.30 | 0.6933 | 0.4674 | 0.0899 | 5.81 | 3.32e+07 |
| mbobj32 | ours | r2 | 16 | 30.93 | 0.8791 | 0.3093 | 0.0624 | 5.81 | 3.32e+07 |
| mbobj32 | ours | r2 | 64 | 35.73 | 0.9608 | 0.1623 | 0.0526 | 6.17 | 3.32e+07 |
| mbobj32 | ours | r2_ld | 1 | 19.47 | 0.4301 | 0.6046 | 0.1568 | 5.80 | 3.32e+07 |
| mbobj32 | ours | r2_ld | 4 | 25.32 | 0.6937 | 0.4688 | 0.0894 | 5.81 | 3.32e+07 |
| mbobj32 | ours | r2_ld | 16 | 30.94 | 0.8795 | 0.3078 | 0.0621 | 5.81 | 3.32e+07 |
| mbobj32 | ours | r2_ld | 64 | 35.74 | 0.9610 | 0.1628 | 0.0525 | 5.81 | 3.32e+07 |
| mbobj32 | ours | r4 | 1 | 19.45 | 0.4299 | 0.6055 | 0.1566 | 6.60 | 3.32e+07 |
| mbobj32 | ours | r4 | 4 | 25.29 | 0.6933 | 0.4681 | 0.0893 | 6.60 | 3.32e+07 |
| mbobj32 | ours | r4 | 16 | 30.91 | 0.8789 | 0.3086 | 0.0621 | 6.60 | 3.32e+07 |
| mbobj32 | ours | r4 | 64 | 35.72 | 0.9607 | 0.1630 | 0.0525 | 6.60 | 3.32e+07 |
| pinhole | ours | default | 1 | 19.49 | 0.4373 | 0.6004 | 0.1565 | 5.38 | 3.32e+07 |
| pinhole | ours | default | 4 | 25.34 | 0.7005 | 0.4617 | 0.0891 | 5.06 | 3.32e+07 |
| pinhole | ours | default | 16 | 30.95 | 0.8829 | 0.3023 | 0.0622 | 5.06 | 3.32e+07 |
| pinhole | ours | default | 64 | 35.72 | 0.9621 | 0.1578 | 0.0526 | 5.06 | 3.32e+07 |

## Frame time relative to pinhole (T4 < 2; plan v2 E1/E4 <= 1.15)

| effect | variant | method | spp | ratio |
|---|---|---|---|---|
| dof16 | ours | moment | 1 | 0.95 |
| dof16 | ours | moment | 4 | 1.01 |
| dof16 | ours | moment | 16 | 1.07 |
| dof16 | ours | moment | 64 | 1.05 |
| dof16 | ours | r1 | 1 | 0.91 |
| dof16 | ours | r1 | 4 | 0.97 |
| dof16 | ours | r1 | 16 | 0.97 |
| dof16 | ours | r1 | 64 | 1.09 |
| dof16 | ours | r2 | 1 | 1.71 |
| dof16 | ours | r2 | 4 | 1.87 |
| dof16 | ours | r2 | 16 | 1.86 |
| dof16 | ours | r2 | 64 | 1.85 |
| dof16 | ours | r2_ld | 1 | 1.71 |
| dof16 | ours | r2_ld | 4 | 1.85 |
| dof16 | ours | r2_ld | 16 | 2.00 |
| dof16 | ours | r2_ld | 64 | 1.85 |
| dof16 | ours | r4 | 1 | 2.41 |
| dof16 | ours | r4 | 4 | 2.58 |
| dof16 | ours | r4 | 16 | 2.58 |
| dof16 | ours | r4 | 64 | 2.57 |
| dof4 | ours | moment | 1 | 0.93 |
| dof4 | ours | moment | 4 | 0.99 |
| dof4 | ours | moment | 16 | 0.99 |
| dof4 | ours | moment | 64 | 1.08 |
| dof4 | ours | r1 | 1 | 0.91 |
| dof4 | ours | r1 | 4 | 0.96 |
| dof4 | ours | r1 | 16 | 0.96 |
| dof4 | ours | r1 | 64 | 0.96 |
| dof4 | ours | r2 | 1 | 1.70 |
| dof4 | ours | r2 | 4 | 1.80 |
| dof4 | ours | r2 | 16 | 1.79 |
| dof4 | ours | r2 | 64 | 1.79 |
| dof4 | ours | r2_ld | 1 | 1.67 |
| dof4 | ours | r2_ld | 4 | 1.80 |
| dof4 | ours | r2_ld | 16 | 1.79 |
| dof4 | ours | r2_ld | 64 | 1.80 |
| dof4 | ours | r4 | 1 | 2.41 |
| dof4 | ours | r4 | 4 | 2.54 |
| dof4 | ours | r4 | 16 | 2.79 |
| dof4 | ours | r4 | 64 | 2.52 |
| dof8 | ours | moment | 1 | 0.93 |
| dof8 | ours | moment | 4 | 0.99 |
| dof8 | ours | moment | 16 | 0.99 |
| dof8 | ours | moment | 64 | 0.99 |
| dof8 | ours | r1 | 1 | 0.91 |
| dof8 | ours | r1 | 4 | 0.97 |
| dof8 | ours | r1 | 16 | 0.97 |
| dof8 | ours | r1 | 64 | 1.01 |
| dof8 | ours | r2 | 1 | 1.69 |
| dof8 | ours | r2 | 4 | 1.83 |
| dof8 | ours | r2 | 16 | 1.89 |
| dof8 | ours | r2 | 64 | 1.81 |
| dof8 | ours | r2_ld | 1 | 1.70 |
| dof8 | ours | r2_ld | 4 | 1.80 |
| dof8 | ours | r2_ld | 16 | 1.96 |
| dof8 | ours | r2_ld | 64 | 1.81 |
| dof8 | ours | r4 | 1 | 2.38 |
| dof8 | ours | r4 | 4 | 2.52 |
| dof8 | ours | r4 | 16 | 2.52 |
| dof8 | ours | r4 | 64 | 2.52 |
| mbcam16 | ours | moment | 1 | 0.93 |
| mbcam16 | ours | moment | 4 | 0.98 |
| mbcam16 | ours | moment | 16 | 0.98 |
| mbcam16 | ours | moment | 64 | 1.04 |
| mbcam16 | ours | r1 | 1 | 0.92 |
| mbcam16 | ours | r1 | 4 | 0.98 |
| mbcam16 | ours | r1 | 16 | 0.98 |
| mbcam16 | ours | r1 | 64 | 0.98 |
| mbcam16 | ours | r2 | 1 | 1.53 |
| mbcam16 | ours | r2 | 4 | 1.61 |
| mbcam16 | ours | r2 | 16 | 1.61 |
| mbcam16 | ours | r2 | 64 | 1.62 |
| mbcam16 | ours | r2_ld | 1 | 1.50 |
| mbcam16 | ours | r2_ld | 4 | 1.60 |
| mbcam16 | ours | r2_ld | 16 | 1.60 |
| mbcam16 | ours | r2_ld | 64 | 1.60 |
| mbcam16 | ours | r4 | 1 | 2.07 |
| mbcam16 | ours | r4 | 4 | 2.18 |
| mbcam16 | ours | r4 | 16 | 2.18 |
| mbcam16 | ours | r4 | 64 | 2.18 |
| mbcam48 | ours | moment | 1 | 0.95 |
| mbcam48 | ours | moment | 4 | 1.00 |
| mbcam48 | ours | moment | 16 | 1.00 |
| mbcam48 | ours | moment | 64 | 1.07 |
| mbcam48 | ours | r1 | 1 | 0.92 |
| mbcam48 | ours | r1 | 4 | 0.98 |
| mbcam48 | ours | r1 | 16 | 0.98 |
| mbcam48 | ours | r1 | 64 | 0.98 |
| mbcam48 | ours | r2 | 1 | 1.54 |
| mbcam48 | ours | r2 | 4 | 1.64 |
| mbcam48 | ours | r2 | 16 | 1.64 |
| mbcam48 | ours | r2 | 64 | 1.64 |
| mbcam48 | ours | r2_ld | 1 | 1.52 |
| mbcam48 | ours | r2_ld | 4 | 1.61 |
| mbcam48 | ours | r2_ld | 16 | 1.61 |
| mbcam48 | ours | r2_ld | 64 | 1.61 |
| mbcam48 | ours | r4 | 1 | 2.07 |
| mbcam48 | ours | r4 | 4 | 2.20 |
| mbcam48 | ours | r4 | 16 | 2.38 |
| mbcam48 | ours | r4 | 64 | 2.20 |
| mbobj32 | ours | moment | 1 | 0.94 |
| mbobj32 | ours | moment | 4 | 1.00 |
| mbobj32 | ours | moment | 16 | 1.00 |
| mbobj32 | ours | moment | 64 | 1.00 |
| mbobj32 | ours | r1 | 1 | 0.91 |
| mbobj32 | ours | r1 | 4 | 0.96 |
| mbobj32 | ours | r1 | 16 | 0.96 |
| mbobj32 | ours | r1 | 64 | 0.96 |
| mbobj32 | ours | r2 | 1 | 1.08 |
| mbobj32 | ours | r2 | 4 | 1.15 |
| mbobj32 | ours | r2 | 16 | 1.15 |
| mbobj32 | ours | r2 | 64 | 1.22 |
| mbobj32 | ours | r2_ld | 1 | 1.08 |
| mbobj32 | ours | r2_ld | 4 | 1.15 |
| mbobj32 | ours | r2_ld | 16 | 1.15 |
| mbobj32 | ours | r2_ld | 64 | 1.15 |
| mbobj32 | ours | r4 | 1 | 1.23 |
| mbobj32 | ours | r4 | 4 | 1.30 |
| mbobj32 | ours | r4 | 16 | 1.30 |
| mbobj32 | ours | r4 | 64 | 1.31 |

## Crop regions (signed bias = mean(test - ref); lum. bias = opacity-mass proxy, mean Rec.709 luminance difference)

| effect | crop | method | variant | frames | cams | signed bias | RMSE | PSNR | lum. bias |
|---|---|---|---|---|---|---|---|---|---|
| dof16 | backrest | moment | ours | 1 | 1 | +0.0084 | 0.1699 | 15.39 | +0.0037 |
| dof16 | backrest | moment | ours | 4 | 1 | +0.0082 | 0.1343 | 17.44 | +0.0036 |
| dof16 | backrest | moment | ours | 16 | 1 | +0.0083 | 0.1240 | 18.13 | +0.0036 |
| dof16 | backrest | moment | ours | 64 | 1 | +0.0083 | 0.1212 | 18.33 | +0.0036 |
| dof16 | backrest | r1 | ours | 1 | 1 | -0.0077 | 0.1723 | 15.28 | -0.0071 |
| dof16 | backrest | r1 | ours | 4 | 1 | -0.0069 | 0.0898 | 20.94 | -0.0075 |
| dof16 | backrest | r1 | ours | 16 | 1 | -0.0057 | 0.0529 | 25.53 | -0.0052 |
| dof16 | backrest | r1 | ours | 64 | 1 | -0.0060 | 0.0239 | 32.45 | -0.0059 |
| dof16 | backrest | r2 | ours | 1 | 1 | -0.0070 | 0.1275 | 17.89 | -0.0073 |
| dof16 | backrest | r2 | ours | 4 | 1 | -0.0055 | 0.0612 | 24.26 | -0.0058 |
| dof16 | backrest | r2 | ours | 16 | 1 | -0.0058 | 0.0309 | 30.20 | -0.0060 |
| dof16 | backrest | r2 | ours | 64 | 1 | -0.0059 | 0.0184 | 34.72 | -0.0060 |
| dof16 | backrest | r2_ld | ours | 1 | 1 | -0.0058 | 0.1315 | 17.62 | -0.0059 |
| dof16 | backrest | r2_ld | ours | 4 | 1 | -0.0061 | 0.0581 | 24.71 | -0.0061 |
| dof16 | backrest | r2_ld | ours | 16 | 1 | -0.0061 | 0.0299 | 30.50 | -0.0061 |
| dof16 | backrest | r2_ld | ours | 64 | 1 | -0.0059 | 0.0175 | 35.14 | -0.0060 |
| dof16 | backrest | r4 | ours | 1 | 1 | -0.0055 | 0.1217 | 18.30 | -0.0056 |
| dof16 | backrest | r4 | ours | 4 | 1 | -0.0059 | 0.0603 | 24.39 | -0.0060 |
| dof16 | backrest | r4 | ours | 16 | 1 | -0.0058 | 0.0323 | 29.82 | -0.0059 |
| dof16 | backrest | r4 | ours | 64 | 1 | -0.0059 | 0.0187 | 34.57 | -0.0060 |
| dof16 | bike_frame | moment | ours | 1 | 1 | +0.0444 | 0.1712 | 15.33 | +0.0436 |
| dof16 | bike_frame | moment | ours | 4 | 1 | +0.0451 | 0.1297 | 17.74 | +0.0443 |
| dof16 | bike_frame | moment | ours | 16 | 1 | +0.0452 | 0.1168 | 18.65 | +0.0443 |
| dof16 | bike_frame | moment | ours | 64 | 1 | +0.0451 | 0.1133 | 18.92 | +0.0443 |
| dof16 | bike_frame | r1 | ours | 1 | 1 | -0.0031 | 0.1714 | 15.32 | -0.0034 |
| dof16 | bike_frame | r1 | ours | 4 | 1 | -0.0031 | 0.0974 | 20.23 | -0.0033 |
| dof16 | bike_frame | r1 | ours | 16 | 1 | -0.0026 | 0.0368 | 28.67 | -0.0028 |
| dof16 | bike_frame | r1 | ours | 64 | 1 | -0.0024 | 0.0210 | 33.56 | -0.0025 |
| dof16 | bike_frame | r2 | ours | 1 | 1 | -0.0021 | 0.1321 | 17.58 | -0.0021 |
| dof16 | bike_frame | r2 | ours | 4 | 1 | -0.0028 | 0.0632 | 23.99 | -0.0030 |
| dof16 | bike_frame | r2 | ours | 16 | 1 | -0.0028 | 0.0338 | 29.41 | -0.0030 |
| dof16 | bike_frame | r2 | ours | 64 | 1 | -0.0027 | 0.0170 | 35.39 | -0.0029 |
| dof16 | bike_frame | r2_ld | ours | 1 | 1 | -0.0036 | 0.1509 | 16.43 | -0.0040 |
| dof16 | bike_frame | r2_ld | ours | 4 | 1 | -0.0029 | 0.0647 | 23.78 | -0.0031 |
| dof16 | bike_frame | r2_ld | ours | 16 | 1 | -0.0025 | 0.0302 | 30.40 | -0.0027 |
| dof16 | bike_frame | r2_ld | ours | 64 | 1 | -0.0026 | 0.0151 | 36.40 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 1 | 1 | -0.0026 | 0.1369 | 17.27 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 4 | 1 | -0.0027 | 0.0695 | 23.17 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0355 | 29.00 | -0.0028 |
| dof16 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0197 | 34.12 | -0.0027 |
| dof16 | white_object | moment | ours | 1 | 1 | +0.2523 | 0.3528 | 9.05 | +0.2432 |
| dof16 | white_object | moment | ours | 4 | 1 | +0.2524 | 0.3237 | 9.80 | +0.2434 |
| dof16 | white_object | moment | ours | 16 | 1 | +0.2530 | 0.3165 | 9.99 | +0.2440 |
| dof16 | white_object | moment | ours | 64 | 1 | +0.2529 | 0.3144 | 10.05 | +0.2439 |
| dof16 | white_object | r1 | ours | 1 | 1 | -0.0320 | 0.1826 | 14.77 | -0.0320 |
| dof16 | white_object | r1 | ours | 4 | 1 | +0.0059 | 0.1274 | 17.90 | +0.0054 |
| dof16 | white_object | r1 | ours | 16 | 1 | -0.0190 | 0.0582 | 24.69 | -0.0191 |
| dof16 | white_object | r1 | ours | 64 | 1 | -0.0142 | 0.0305 | 30.33 | -0.0143 |
| dof16 | white_object | r2 | ours | 1 | 1 | -0.0025 | 0.1509 | 16.43 | -0.0029 |
| dof16 | white_object | r2 | ours | 4 | 1 | -0.0015 | 0.0709 | 22.99 | -0.0020 |
| dof16 | white_object | r2 | ours | 16 | 1 | -0.0038 | 0.0348 | 29.16 | -0.0042 |
| dof16 | white_object | r2 | ours | 64 | 1 | -0.0074 | 0.0192 | 34.35 | -0.0077 |
| dof16 | white_object | r2_ld | ours | 1 | 1 | -0.0163 | 0.1379 | 17.21 | -0.0164 |
| dof16 | white_object | r2_ld | ours | 4 | 1 | -0.0119 | 0.0668 | 23.50 | -0.0121 |
| dof16 | white_object | r2_ld | ours | 16 | 1 | -0.0093 | 0.0342 | 29.32 | -0.0095 |
| dof16 | white_object | r2_ld | ours | 64 | 1 | -0.0082 | 0.0184 | 34.72 | -0.0085 |
| dof16 | white_object | r4 | ours | 1 | 1 | -0.0075 | 0.1512 | 16.41 | -0.0077 |
| dof16 | white_object | r4 | ours | 4 | 1 | -0.0045 | 0.0692 | 23.19 | -0.0050 |
| dof16 | white_object | r4 | ours | 16 | 1 | -0.0095 | 0.0372 | 28.58 | -0.0098 |
| dof16 | white_object | r4 | ours | 64 | 1 | -0.0082 | 0.0205 | 33.78 | -0.0086 |
| dof4 | backrest | moment | ours | 1 | 1 | -0.0014 | 0.1387 | 17.16 | -0.0045 |
| dof4 | backrest | moment | ours | 4 | 1 | -0.0013 | 0.1043 | 19.63 | -0.0043 |
| dof4 | backrest | moment | ours | 16 | 1 | -0.0012 | 0.0936 | 20.57 | -0.0042 |
| dof4 | backrest | moment | ours | 64 | 1 | -0.0012 | 0.0907 | 20.85 | -0.0042 |
| dof4 | backrest | r1 | ours | 1 | 1 | -0.0071 | 0.1647 | 15.67 | -0.0069 |
| dof4 | backrest | r1 | ours | 4 | 1 | -0.0052 | 0.0728 | 22.76 | -0.0055 |
| dof4 | backrest | r1 | ours | 16 | 1 | -0.0050 | 0.0411 | 27.73 | -0.0051 |
| dof4 | backrest | r1 | ours | 64 | 1 | -0.0049 | 0.0178 | 34.99 | -0.0049 |
| dof4 | backrest | r2 | ours | 1 | 1 | -0.0054 | 0.1302 | 17.71 | -0.0049 |
| dof4 | backrest | r2 | ours | 4 | 1 | -0.0051 | 0.0551 | 25.17 | -0.0052 |
| dof4 | backrest | r2 | ours | 16 | 1 | -0.0048 | 0.0285 | 30.89 | -0.0049 |
| dof4 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0152 | 36.36 | -0.0048 |
| dof4 | backrest | r2_ld | ours | 1 | 1 | -0.0048 | 0.1082 | 19.32 | -0.0048 |
| dof4 | backrest | r2_ld | ours | 4 | 1 | -0.0050 | 0.0536 | 25.42 | -0.0051 |
| dof4 | backrest | r2_ld | ours | 16 | 1 | -0.0048 | 0.0255 | 31.87 | -0.0048 |
| dof4 | backrest | r2_ld | ours | 64 | 1 | -0.0048 | 0.0133 | 37.51 | -0.0049 |
| dof4 | backrest | r4 | ours | 1 | 1 | -0.0047 | 0.1214 | 18.32 | -0.0048 |
| dof4 | backrest | r4 | ours | 4 | 1 | -0.0047 | 0.0589 | 24.60 | -0.0048 |
| dof4 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0312 | 30.11 | -0.0049 |
| dof4 | backrest | r4 | ours | 64 | 1 | -0.0047 | 0.0163 | 35.75 | -0.0048 |
| dof4 | bike_frame | moment | ours | 1 | 1 | +0.0061 | 0.1235 | 18.17 | +0.0058 |
| dof4 | bike_frame | moment | ours | 4 | 1 | +0.0064 | 0.0674 | 23.42 | +0.0062 |
| dof4 | bike_frame | moment | ours | 16 | 1 | +0.0064 | 0.0426 | 27.41 | +0.0062 |
| dof4 | bike_frame | moment | ours | 64 | 1 | +0.0065 | 0.0337 | 29.45 | +0.0063 |
| dof4 | bike_frame | r1 | ours | 1 | 1 | -0.0028 | 0.1288 | 17.80 | -0.0030 |
| dof4 | bike_frame | r1 | ours | 4 | 1 | -0.0029 | 0.0620 | 24.15 | -0.0031 |
| dof4 | bike_frame | r1 | ours | 16 | 1 | -0.0027 | 0.0326 | 29.74 | -0.0029 |
| dof4 | bike_frame | r1 | ours | 64 | 1 | -0.0026 | 0.0173 | 35.26 | -0.0027 |
| dof4 | bike_frame | r2 | ours | 1 | 1 | -0.0037 | 0.1257 | 18.01 | -0.0039 |
| dof4 | bike_frame | r2 | ours | 4 | 1 | -0.0027 | 0.0632 | 23.99 | -0.0029 |
| dof4 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0319 | 29.94 | -0.0028 |
| dof4 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0159 | 35.97 | -0.0028 |
| dof4 | bike_frame | r2_ld | ours | 1 | 1 | -0.0028 | 0.1199 | 18.43 | -0.0030 |
| dof4 | bike_frame | r2_ld | ours | 4 | 1 | -0.0024 | 0.0593 | 24.54 | -0.0025 |
| dof4 | bike_frame | r2_ld | ours | 16 | 1 | -0.0026 | 0.0301 | 30.43 | -0.0028 |
| dof4 | bike_frame | r2_ld | ours | 64 | 1 | -0.0027 | 0.0159 | 35.95 | -0.0029 |
| dof4 | bike_frame | r4 | ours | 1 | 1 | -0.0026 | 0.1265 | 17.96 | -0.0028 |
| dof4 | bike_frame | r4 | ours | 4 | 1 | -0.0026 | 0.0633 | 23.97 | -0.0027 |
| dof4 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0318 | 29.95 | -0.0028 |
| dof4 | bike_frame | r4 | ours | 64 | 1 | -0.0027 | 0.0169 | 35.44 | -0.0028 |
| dof4 | white_object | moment | ours | 1 | 1 | +0.0669 | 0.2133 | 13.42 | +0.0636 |
| dof4 | white_object | moment | ours | 4 | 1 | +0.0680 | 0.1832 | 14.74 | +0.0648 |
| dof4 | white_object | moment | ours | 16 | 1 | +0.0679 | 0.1746 | 15.16 | +0.0647 |
| dof4 | white_object | moment | ours | 64 | 1 | +0.0677 | 0.1721 | 15.28 | +0.0644 |
| dof4 | white_object | r1 | ours | 1 | 1 | -0.0263 | 0.1707 | 15.36 | -0.0262 |
| dof4 | white_object | r1 | ours | 4 | 1 | -0.0019 | 0.0786 | 22.09 | -0.0024 |
| dof4 | white_object | r1 | ours | 16 | 1 | -0.0048 | 0.0466 | 26.63 | -0.0053 |
| dof4 | white_object | r1 | ours | 64 | 1 | -0.0082 | 0.0208 | 33.63 | -0.0085 |
| dof4 | white_object | r2 | ours | 1 | 1 | -0.0225 | 0.1537 | 16.27 | -0.0226 |
| dof4 | white_object | r2 | ours | 4 | 1 | -0.0087 | 0.0640 | 23.87 | -0.0091 |
| dof4 | white_object | r2 | ours | 16 | 1 | -0.0064 | 0.0335 | 29.51 | -0.0067 |
| dof4 | white_object | r2 | ours | 64 | 1 | -0.0086 | 0.0190 | 34.45 | -0.0089 |
| dof4 | white_object | r2_ld | ours | 1 | 1 | -0.0178 | 0.1288 | 17.80 | -0.0179 |
| dof4 | white_object | r2_ld | ours | 4 | 1 | -0.0038 | 0.0646 | 23.79 | -0.0042 |
| dof4 | white_object | r2_ld | ours | 16 | 1 | -0.0071 | 0.0314 | 30.07 | -0.0074 |
| dof4 | white_object | r2_ld | ours | 64 | 1 | -0.0075 | 0.0169 | 35.46 | -0.0078 |
| dof4 | white_object | r4 | ours | 1 | 1 | -0.0031 | 0.1419 | 16.96 | -0.0036 |
| dof4 | white_object | r4 | ours | 4 | 1 | -0.0081 | 0.0675 | 23.42 | -0.0084 |
| dof4 | white_object | r4 | ours | 16 | 1 | -0.0081 | 0.0359 | 28.89 | -0.0084 |
| dof4 | white_object | r4 | ours | 64 | 1 | -0.0072 | 0.0192 | 34.32 | -0.0076 |
| dof8 | backrest | moment | ours | 1 | 1 | +0.0057 | 0.1555 | 16.17 | +0.0020 |
| dof8 | backrest | moment | ours | 4 | 1 | +0.0060 | 0.1216 | 18.30 | +0.0023 |
| dof8 | backrest | moment | ours | 16 | 1 | +0.0059 | 0.1113 | 19.07 | +0.0022 |
| dof8 | backrest | moment | ours | 64 | 1 | +0.0059 | 0.1086 | 19.29 | +0.0022 |
| dof8 | backrest | r1 | ours | 1 | 1 | -0.0061 | 0.1702 | 15.38 | -0.0057 |
| dof8 | backrest | r1 | ours | 4 | 1 | -0.0050 | 0.0791 | 22.04 | -0.0055 |
| dof8 | backrest | r1 | ours | 16 | 1 | -0.0044 | 0.0392 | 28.13 | -0.0043 |
| dof8 | backrest | r1 | ours | 64 | 1 | -0.0047 | 0.0227 | 32.88 | -0.0047 |
| dof8 | backrest | r2 | ours | 1 | 1 | -0.0058 | 0.1186 | 18.52 | -0.0058 |
| dof8 | backrest | r2 | ours | 4 | 1 | -0.0051 | 0.0564 | 24.97 | -0.0054 |
| dof8 | backrest | r2 | ours | 16 | 1 | -0.0047 | 0.0287 | 30.84 | -0.0048 |
| dof8 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0150 | 36.50 | -0.0048 |
| dof8 | backrest | r2_ld | ours | 1 | 1 | -0.0040 | 0.1148 | 18.80 | -0.0043 |
| dof8 | backrest | r2_ld | ours | 4 | 1 | -0.0046 | 0.0551 | 25.17 | -0.0048 |
| dof8 | backrest | r2_ld | ours | 16 | 1 | -0.0048 | 0.0265 | 31.54 | -0.0048 |
| dof8 | backrest | r2_ld | ours | 64 | 1 | -0.0048 | 0.0144 | 36.82 | -0.0049 |
| dof8 | backrest | r4 | ours | 1 | 1 | -0.0056 | 0.1172 | 18.62 | -0.0056 |
| dof8 | backrest | r4 | ours | 4 | 1 | -0.0050 | 0.0622 | 24.13 | -0.0049 |
| dof8 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0292 | 30.71 | -0.0049 |
| dof8 | backrest | r4 | ours | 64 | 1 | -0.0048 | 0.0152 | 36.35 | -0.0049 |
| dof8 | bike_frame | moment | ours | 1 | 1 | +0.0190 | 0.1390 | 17.14 | +0.0185 |
| dof8 | bike_frame | moment | ours | 4 | 1 | +0.0199 | 0.0892 | 21.00 | +0.0195 |
| dof8 | bike_frame | moment | ours | 16 | 1 | +0.0197 | 0.0709 | 22.99 | +0.0193 |
| dof8 | bike_frame | moment | ours | 64 | 1 | +0.0198 | 0.0655 | 23.67 | +0.0195 |
| dof8 | bike_frame | r1 | ours | 1 | 1 | -0.0043 | 0.1625 | 15.78 | -0.0046 |
| dof8 | bike_frame | r1 | ours | 4 | 1 | -0.0025 | 0.0897 | 20.94 | -0.0027 |
| dof8 | bike_frame | r1 | ours | 16 | 1 | -0.0026 | 0.0385 | 28.30 | -0.0028 |
| dof8 | bike_frame | r1 | ours | 64 | 1 | -0.0026 | 0.0194 | 34.24 | -0.0027 |
| dof8 | bike_frame | r2 | ours | 1 | 1 | -0.0027 | 0.1198 | 18.43 | -0.0029 |
| dof8 | bike_frame | r2 | ours | 4 | 1 | -0.0028 | 0.0607 | 24.33 | -0.0029 |
| dof8 | bike_frame | r2 | ours | 16 | 1 | -0.0022 | 0.0382 | 28.37 | -0.0023 |
| dof8 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0160 | 35.91 | -0.0027 |
| dof8 | bike_frame | r2_ld | ours | 1 | 1 | -0.0026 | 0.1272 | 17.91 | -0.0027 |
| dof8 | bike_frame | r2_ld | ours | 4 | 1 | -0.0025 | 0.0606 | 24.36 | -0.0026 |
| dof8 | bike_frame | r2_ld | ours | 16 | 1 | -0.0026 | 0.0300 | 30.46 | -0.0027 |
| dof8 | bike_frame | r2_ld | ours | 64 | 1 | -0.0026 | 0.0151 | 36.40 | -0.0027 |
| dof8 | bike_frame | r4 | ours | 1 | 1 | -0.0030 | 0.1392 | 17.13 | -0.0032 |
| dof8 | bike_frame | r4 | ours | 4 | 1 | -0.0027 | 0.0672 | 23.46 | -0.0028 |
| dof8 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0343 | 29.29 | -0.0028 |
| dof8 | bike_frame | r4 | ours | 64 | 1 | -0.0027 | 0.0201 | 33.92 | -0.0029 |
| dof8 | white_object | moment | ours | 1 | 1 | +0.1507 | 0.2840 | 10.93 | +0.1448 |
| dof8 | white_object | moment | ours | 4 | 1 | +0.1509 | 0.2580 | 11.77 | +0.1450 |
| dof8 | white_object | moment | ours | 16 | 1 | +0.1512 | 0.2510 | 12.01 | +0.1453 |
| dof8 | white_object | moment | ours | 64 | 1 | +0.1510 | 0.2490 | 12.08 | +0.1452 |
| dof8 | white_object | r1 | ours | 1 | 1 | -0.0366 | 0.1792 | 14.93 | -0.0366 |
| dof8 | white_object | r1 | ours | 4 | 1 | +0.0188 | 0.1054 | 19.54 | +0.0178 |
| dof8 | white_object | r1 | ours | 16 | 1 | -0.0147 | 0.0467 | 26.61 | -0.0150 |
| dof8 | white_object | r1 | ours | 64 | 1 | -0.0105 | 0.0242 | 32.34 | -0.0108 |
| dof8 | white_object | r2 | ours | 1 | 1 | -0.0080 | 0.1309 | 17.66 | -0.0083 |
| dof8 | white_object | r2 | ours | 4 | 1 | -0.0074 | 0.0695 | 23.17 | -0.0079 |
| dof8 | white_object | r2 | ours | 16 | 1 | -0.0047 | 0.0342 | 29.32 | -0.0051 |
| dof8 | white_object | r2 | ours | 64 | 1 | -0.0072 | 0.0181 | 34.83 | -0.0076 |
| dof8 | white_object | r2_ld | ours | 1 | 1 | +0.0034 | 0.1331 | 17.52 | +0.0027 |
| dof8 | white_object | r2_ld | ours | 4 | 1 | -0.0025 | 0.0661 | 23.60 | -0.0030 |
| dof8 | white_object | r2_ld | ours | 16 | 1 | -0.0085 | 0.0321 | 29.86 | -0.0089 |
| dof8 | white_object | r2_ld | ours | 64 | 1 | -0.0082 | 0.0175 | 35.14 | -0.0085 |
| dof8 | white_object | r4 | ours | 1 | 1 | -0.0076 | 0.1392 | 17.13 | -0.0080 |
| dof8 | white_object | r4 | ours | 4 | 1 | -0.0116 | 0.0782 | 22.14 | -0.0118 |
| dof8 | white_object | r4 | ours | 16 | 1 | -0.0079 | 0.0353 | 29.04 | -0.0082 |
| dof8 | white_object | r4 | ours | 64 | 1 | -0.0073 | 0.0182 | 34.80 | -0.0077 |
| mbcam16 | backrest | moment | ours | 1 | 1 | +0.0067 | 0.1335 | 17.49 | +0.0057 |
| mbcam16 | backrest | moment | ours | 4 | 1 | +0.0066 | 0.0980 | 20.18 | +0.0057 |
| mbcam16 | backrest | moment | ours | 16 | 1 | +0.0069 | 0.0871 | 21.20 | +0.0059 |
| mbcam16 | backrest | moment | ours | 64 | 1 | +0.0068 | 0.0841 | 21.50 | +0.0059 |
| mbcam16 | backrest | r1 | ours | 1 | 1 | -0.0066 | 0.1375 | 17.24 | -0.0066 |
| mbcam16 | backrest | r1 | ours | 4 | 1 | -0.0043 | 0.0755 | 22.44 | -0.0044 |
| mbcam16 | backrest | r1 | ours | 16 | 1 | -0.0050 | 0.0305 | 30.33 | -0.0050 |
| mbcam16 | backrest | r1 | ours | 64 | 1 | -0.0049 | 0.0175 | 35.12 | -0.0049 |
| mbcam16 | backrest | r2 | ours | 1 | 1 | -0.0049 | 0.0967 | 20.29 | -0.0049 |
| mbcam16 | backrest | r2 | ours | 4 | 1 | -0.0048 | 0.0489 | 26.21 | -0.0049 |
| mbcam16 | backrest | r2 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.05 | -0.0049 |
| mbcam16 | backrest | r2 | ours | 64 | 1 | -0.0048 | 0.0141 | 37.03 | -0.0048 |
| mbcam16 | backrest | r2_ld | ours | 1 | 1 | -0.0049 | 0.0957 | 20.38 | -0.0050 |
| mbcam16 | backrest | r2_ld | ours | 4 | 1 | -0.0048 | 0.0476 | 26.45 | -0.0049 |
| mbcam16 | backrest | r2_ld | ours | 16 | 1 | -0.0049 | 0.0245 | 32.23 | -0.0049 |
| mbcam16 | backrest | r2_ld | ours | 64 | 1 | -0.0048 | 0.0136 | 37.32 | -0.0048 |
| mbcam16 | backrest | r4 | ours | 1 | 1 | -0.0048 | 0.1059 | 19.50 | -0.0049 |
| mbcam16 | backrest | r4 | ours | 4 | 1 | -0.0047 | 0.0515 | 25.76 | -0.0048 |
| mbcam16 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0258 | 31.76 | -0.0049 |
| mbcam16 | backrest | r4 | ours | 64 | 1 | -0.0048 | 0.0141 | 37.01 | -0.0049 |
| mbcam16 | bike_frame | moment | ours | 1 | 1 | +0.0505 | 0.1825 | 14.78 | +0.0500 |
| mbcam16 | bike_frame | moment | ours | 4 | 1 | +0.0511 | 0.1470 | 16.65 | +0.0506 |
| mbcam16 | bike_frame | moment | ours | 16 | 1 | +0.0510 | 0.1364 | 17.31 | +0.0506 |
| mbcam16 | bike_frame | moment | ours | 64 | 1 | +0.0510 | 0.1336 | 17.49 | +0.0506 |
| mbcam16 | bike_frame | r1 | ours | 1 | 1 | -0.0036 | 0.1970 | 14.11 | -0.0038 |
| mbcam16 | bike_frame | r1 | ours | 4 | 1 | -0.0032 | 0.0885 | 21.06 | -0.0034 |
| mbcam16 | bike_frame | r1 | ours | 16 | 1 | -0.0029 | 0.0513 | 25.79 | -0.0031 |
| mbcam16 | bike_frame | r1 | ours | 64 | 1 | -0.0028 | 0.0216 | 33.33 | -0.0030 |
| mbcam16 | bike_frame | r2 | ours | 1 | 1 | -0.0030 | 0.1204 | 18.39 | -0.0032 |
| mbcam16 | bike_frame | r2 | ours | 4 | 1 | -0.0029 | 0.0605 | 24.36 | -0.0031 |
| mbcam16 | bike_frame | r2 | ours | 16 | 1 | -0.0029 | 0.0319 | 29.93 | -0.0031 |
| mbcam16 | bike_frame | r2 | ours | 64 | 1 | -0.0028 | 0.0159 | 35.95 | -0.0030 |
| mbcam16 | bike_frame | r2_ld | ours | 1 | 1 | -0.0029 | 0.1209 | 18.35 | -0.0032 |
| mbcam16 | bike_frame | r2_ld | ours | 4 | 1 | -0.0027 | 0.0589 | 24.60 | -0.0029 |
| mbcam16 | bike_frame | r2_ld | ours | 16 | 1 | -0.0028 | 0.0296 | 30.56 | -0.0030 |
| mbcam16 | bike_frame | r2_ld | ours | 64 | 1 | -0.0028 | 0.0156 | 36.12 | -0.0030 |
| mbcam16 | bike_frame | r4 | ours | 1 | 1 | -0.0030 | 0.1328 | 17.54 | -0.0032 |
| mbcam16 | bike_frame | r4 | ours | 4 | 1 | -0.0028 | 0.0660 | 23.60 | -0.0030 |
| mbcam16 | bike_frame | r4 | ours | 16 | 1 | -0.0027 | 0.0337 | 29.44 | -0.0029 |
| mbcam16 | bike_frame | r4 | ours | 64 | 1 | -0.0028 | 0.0185 | 34.64 | -0.0030 |
| mbcam16 | white_object | moment | ours | 1 | 1 | +0.0270 | 0.1540 | 16.25 | +0.0251 |
| mbcam16 | white_object | moment | ours | 4 | 1 | +0.0265 | 0.1077 | 19.36 | +0.0247 |
| mbcam16 | white_object | moment | ours | 16 | 1 | +0.0267 | 0.0932 | 20.61 | +0.0249 |
| mbcam16 | white_object | moment | ours | 64 | 1 | +0.0268 | 0.0889 | 21.02 | +0.0249 |
| mbcam16 | white_object | r1 | ours | 1 | 1 | -0.0181 | 0.1601 | 15.91 | -0.0185 |
| mbcam16 | white_object | r1 | ours | 4 | 1 | -0.0031 | 0.0910 | 20.82 | -0.0036 |
| mbcam16 | white_object | r1 | ours | 16 | 1 | -0.0087 | 0.0373 | 28.57 | -0.0091 |
| mbcam16 | white_object | r1 | ours | 64 | 1 | -0.0077 | 0.0219 | 33.20 | -0.0080 |
| mbcam16 | white_object | r2 | ours | 1 | 1 | -0.0066 | 0.1162 | 18.70 | -0.0071 |
| mbcam16 | white_object | r2 | ours | 4 | 1 | -0.0064 | 0.0595 | 24.50 | -0.0068 |
| mbcam16 | white_object | r2 | ours | 16 | 1 | -0.0069 | 0.0301 | 30.43 | -0.0074 |
| mbcam16 | white_object | r2 | ours | 64 | 1 | -0.0070 | 0.0166 | 35.61 | -0.0074 |
| mbcam16 | white_object | r2_ld | ours | 1 | 1 | -0.0057 | 0.1164 | 18.68 | -0.0061 |
| mbcam16 | white_object | r2_ld | ours | 4 | 1 | -0.0070 | 0.0569 | 24.90 | -0.0074 |
| mbcam16 | white_object | r2_ld | ours | 16 | 1 | -0.0068 | 0.0292 | 30.70 | -0.0072 |
| mbcam16 | white_object | r2_ld | ours | 64 | 1 | -0.0071 | 0.0161 | 35.87 | -0.0075 |
| mbcam16 | white_object | r4 | ours | 1 | 1 | -0.0081 | 0.1263 | 17.97 | -0.0086 |
| mbcam16 | white_object | r4 | ours | 4 | 1 | -0.0068 | 0.0618 | 24.19 | -0.0072 |
| mbcam16 | white_object | r4 | ours | 16 | 1 | -0.0069 | 0.0309 | 30.20 | -0.0073 |
| mbcam16 | white_object | r4 | ours | 64 | 1 | -0.0070 | 0.0167 | 35.57 | -0.0074 |
| mbcam48 | backrest | moment | ours | 1 | 1 | +0.0201 | 0.1741 | 15.18 | +0.0181 |
| mbcam48 | backrest | moment | ours | 4 | 1 | +0.0202 | 0.1427 | 16.91 | +0.0183 |
| mbcam48 | backrest | moment | ours | 16 | 1 | +0.0202 | 0.1333 | 17.50 | +0.0183 |
| mbcam48 | backrest | moment | ours | 64 | 1 | +0.0202 | 0.1310 | 17.65 | +0.0182 |
| mbcam48 | backrest | r1 | ours | 1 | 1 | -0.0071 | 0.1571 | 16.07 | -0.0068 |
| mbcam48 | backrest | r1 | ours | 4 | 1 | -0.0045 | 0.0862 | 21.29 | -0.0045 |
| mbcam48 | backrest | r1 | ours | 16 | 1 | -0.0053 | 0.0441 | 27.11 | -0.0054 |
| mbcam48 | backrest | r1 | ours | 64 | 1 | -0.0051 | 0.0181 | 34.85 | -0.0052 |
| mbcam48 | backrest | r2 | ours | 1 | 1 | -0.0054 | 0.0995 | 20.04 | -0.0054 |
| mbcam48 | backrest | r2 | ours | 4 | 1 | -0.0052 | 0.0543 | 25.31 | -0.0053 |
| mbcam48 | backrest | r2 | ours | 16 | 1 | -0.0054 | 0.0265 | 31.54 | -0.0054 |
| mbcam48 | backrest | r2 | ours | 64 | 1 | -0.0053 | 0.0158 | 36.03 | -0.0053 |
| mbcam48 | backrest | r2_ld | ours | 1 | 1 | -0.0051 | 0.0998 | 20.01 | -0.0052 |
| mbcam48 | backrest | r2_ld | ours | 4 | 1 | -0.0055 | 0.0493 | 26.14 | -0.0055 |
| mbcam48 | backrest | r2_ld | ours | 16 | 1 | -0.0052 | 0.0251 | 32.01 | -0.0053 |
| mbcam48 | backrest | r2_ld | ours | 64 | 1 | -0.0052 | 0.0147 | 36.65 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 1 | 1 | -0.0054 | 0.1058 | 19.51 | -0.0055 |
| mbcam48 | backrest | r4 | ours | 4 | 1 | -0.0055 | 0.0535 | 25.43 | -0.0055 |
| mbcam48 | backrest | r4 | ours | 16 | 1 | -0.0052 | 0.0280 | 31.06 | -0.0053 |
| mbcam48 | backrest | r4 | ours | 64 | 1 | -0.0053 | 0.0164 | 35.70 | -0.0053 |
| mbcam48 | bike_frame | moment | ours | 1 | 1 | +0.1283 | 0.2778 | 11.12 | +0.1272 |
| mbcam48 | bike_frame | moment | ours | 4 | 1 | +0.1289 | 0.2526 | 11.95 | +0.1280 |
| mbcam48 | bike_frame | moment | ours | 16 | 1 | +0.1291 | 0.2456 | 12.20 | +0.1281 |
| mbcam48 | bike_frame | moment | ours | 64 | 1 | +0.1291 | 0.2439 | 12.26 | +0.1281 |
| mbcam48 | bike_frame | r1 | ours | 1 | 1 | -0.0029 | 0.2149 | 13.36 | -0.0032 |
| mbcam48 | bike_frame | r1 | ours | 4 | 1 | -0.0028 | 0.1289 | 17.79 | -0.0030 |
| mbcam48 | bike_frame | r1 | ours | 16 | 1 | -0.0031 | 0.0515 | 25.76 | -0.0033 |
| mbcam48 | bike_frame | r1 | ours | 64 | 1 | -0.0023 | 0.0322 | 29.84 | -0.0025 |
| mbcam48 | bike_frame | r2 | ours | 1 | 1 | -0.0020 | 0.1335 | 17.49 | -0.0022 |
| mbcam48 | bike_frame | r2 | ours | 4 | 1 | -0.0024 | 0.0670 | 23.47 | -0.0026 |
| mbcam48 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0355 | 29.00 | -0.0028 |
| mbcam48 | bike_frame | r2 | ours | 64 | 1 | -0.0026 | 0.0163 | 35.78 | -0.0028 |
| mbcam48 | bike_frame | r2_ld | ours | 1 | 1 | -0.0027 | 0.1275 | 17.89 | -0.0030 |
| mbcam48 | bike_frame | r2_ld | ours | 4 | 1 | -0.0026 | 0.0603 | 24.40 | -0.0029 |
| mbcam48 | bike_frame | r2_ld | ours | 16 | 1 | -0.0026 | 0.0296 | 30.57 | -0.0028 |
| mbcam48 | bike_frame | r2_ld | ours | 64 | 1 | -0.0027 | 0.0153 | 36.28 | -0.0029 |
| mbcam48 | bike_frame | r4 | ours | 1 | 1 | -0.0028 | 0.1612 | 15.85 | -0.0030 |
| mbcam48 | bike_frame | r4 | ours | 4 | 1 | -0.0027 | 0.0772 | 22.24 | -0.0030 |
| mbcam48 | bike_frame | r4 | ours | 16 | 1 | -0.0025 | 0.0353 | 29.06 | -0.0028 |
| mbcam48 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0189 | 34.46 | -0.0029 |
| mbcam48 | white_object | moment | ours | 1 | 1 | +0.0724 | 0.1948 | 14.21 | +0.0690 |
| mbcam48 | white_object | moment | ours | 4 | 1 | +0.0733 | 0.1532 | 16.30 | +0.0699 |
| mbcam48 | white_object | moment | ours | 16 | 1 | +0.0730 | 0.1396 | 17.10 | +0.0696 |
| mbcam48 | white_object | moment | ours | 64 | 1 | +0.0728 | 0.1363 | 17.31 | +0.0694 |
| mbcam48 | white_object | r1 | ours | 1 | 1 | -0.0229 | 0.1715 | 15.32 | -0.0239 |
| mbcam48 | white_object | r1 | ours | 4 | 1 | -0.0018 | 0.0979 | 20.19 | -0.0026 |
| mbcam48 | white_object | r1 | ours | 16 | 1 | -0.0074 | 0.0482 | 26.34 | -0.0079 |
| mbcam48 | white_object | r1 | ours | 64 | 1 | -0.0066 | 0.0196 | 34.15 | -0.0072 |
| mbcam48 | white_object | r2 | ours | 1 | 1 | -0.0072 | 0.1165 | 18.67 | -0.0078 |
| mbcam48 | white_object | r2 | ours | 4 | 1 | -0.0065 | 0.0626 | 24.07 | -0.0072 |
| mbcam48 | white_object | r2 | ours | 16 | 1 | -0.0082 | 0.0303 | 30.38 | -0.0088 |
| mbcam48 | white_object | r2 | ours | 64 | 1 | -0.0075 | 0.0174 | 35.16 | -0.0082 |
| mbcam48 | white_object | r2_ld | ours | 1 | 1 | -0.0048 | 0.1172 | 18.62 | -0.0054 |
| mbcam48 | white_object | r2_ld | ours | 4 | 1 | -0.0089 | 0.0571 | 24.86 | -0.0095 |
| mbcam48 | white_object | r2_ld | ours | 16 | 1 | -0.0073 | 0.0285 | 30.90 | -0.0080 |
| mbcam48 | white_object | r2_ld | ours | 64 | 1 | -0.0073 | 0.0158 | 36.02 | -0.0080 |
| mbcam48 | white_object | r4 | ours | 1 | 1 | -0.0083 | 0.1215 | 18.31 | -0.0090 |
| mbcam48 | white_object | r4 | ours | 4 | 1 | -0.0079 | 0.0620 | 24.15 | -0.0086 |
| mbcam48 | white_object | r4 | ours | 16 | 1 | -0.0076 | 0.0316 | 30.00 | -0.0082 |
| mbcam48 | white_object | r4 | ours | 64 | 1 | -0.0075 | 0.0178 | 35.00 | -0.0082 |
| mbobj32 | backrest | moment | ours | 1 | 1 | -0.0052 | 0.0932 | 20.61 | -0.0052 |
| mbobj32 | backrest | moment | ours | 4 | 1 | -0.0049 | 0.0476 | 26.46 | -0.0050 |
| mbobj32 | backrest | moment | ours | 16 | 1 | -0.0048 | 0.0251 | 32.02 | -0.0049 |
| mbobj32 | backrest | moment | ours | 64 | 1 | -0.0048 | 0.0146 | 36.74 | -0.0048 |
| mbobj32 | backrest | r1 | ours | 1 | 1 | -0.0051 | 0.0934 | 20.59 | -0.0052 |
| mbobj32 | backrest | r1 | ours | 4 | 1 | -0.0048 | 0.0476 | 26.45 | -0.0048 |
| mbobj32 | backrest | r1 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.03 | -0.0049 |
| mbobj32 | backrest | r1 | ours | 64 | 1 | -0.0047 | 0.0145 | 36.76 | -0.0048 |
| mbobj32 | backrest | r2 | ours | 1 | 1 | -0.0051 | 0.0935 | 20.58 | -0.0051 |
| mbobj32 | backrest | r2 | ours | 4 | 1 | -0.0048 | 0.0477 | 26.44 | -0.0049 |
| mbobj32 | backrest | r2 | ours | 16 | 1 | -0.0047 | 0.0250 | 32.05 | -0.0048 |
| mbobj32 | backrest | r2 | ours | 64 | 1 | -0.0047 | 0.0145 | 36.75 | -0.0048 |
| mbobj32 | backrest | r2_ld | ours | 1 | 1 | -0.0052 | 0.0933 | 20.60 | -0.0053 |
| mbobj32 | backrest | r2_ld | ours | 4 | 1 | -0.0048 | 0.0476 | 26.45 | -0.0048 |
| mbobj32 | backrest | r2_ld | ours | 16 | 1 | -0.0047 | 0.0250 | 32.06 | -0.0048 |
| mbobj32 | backrest | r2_ld | ours | 64 | 1 | -0.0047 | 0.0145 | 36.76 | -0.0048 |
| mbobj32 | backrest | r4 | ours | 1 | 1 | -0.0053 | 0.0933 | 20.60 | -0.0054 |
| mbobj32 | backrest | r4 | ours | 4 | 1 | -0.0049 | 0.0477 | 26.43 | -0.0049 |
| mbobj32 | backrest | r4 | ours | 16 | 1 | -0.0048 | 0.0250 | 32.05 | -0.0049 |
| mbobj32 | backrest | r4 | ours | 64 | 1 | -0.0047 | 0.0145 | 36.76 | -0.0048 |
| mbobj32 | bike_frame | moment | ours | 1 | 1 | -0.0041 | 0.1168 | 18.65 | -0.0043 |
| mbobj32 | bike_frame | moment | ours | 4 | 1 | -0.0034 | 0.0604 | 24.38 | -0.0036 |
| mbobj32 | bike_frame | moment | ours | 16 | 1 | -0.0033 | 0.0336 | 29.49 | -0.0034 |
| mbobj32 | bike_frame | moment | ours | 64 | 1 | -0.0032 | 0.0221 | 33.10 | -0.0034 |
| mbobj32 | bike_frame | r1 | ours | 1 | 1 | -0.0031 | 0.1173 | 18.61 | -0.0033 |
| mbobj32 | bike_frame | r1 | ours | 4 | 1 | -0.0028 | 0.0600 | 24.44 | -0.0030 |
| mbobj32 | bike_frame | r1 | ours | 16 | 1 | -0.0025 | 0.0320 | 29.91 | -0.0027 |
| mbobj32 | bike_frame | r1 | ours | 64 | 1 | -0.0026 | 0.0193 | 34.28 | -0.0028 |
| mbobj32 | bike_frame | r2 | ours | 1 | 1 | -0.0029 | 0.1159 | 18.72 | -0.0031 |
| mbobj32 | bike_frame | r2 | ours | 4 | 1 | -0.0026 | 0.0594 | 24.52 | -0.0028 |
| mbobj32 | bike_frame | r2 | ours | 16 | 1 | -0.0026 | 0.0316 | 30.01 | -0.0028 |
| mbobj32 | bike_frame | r2 | ours | 64 | 1 | -0.0027 | 0.0193 | 34.29 | -0.0028 |
| mbobj32 | bike_frame | r2_ld | ours | 1 | 1 | -0.0031 | 0.1162 | 18.70 | -0.0033 |
| mbobj32 | bike_frame | r2_ld | ours | 4 | 1 | -0.0027 | 0.0593 | 24.53 | -0.0029 |
| mbobj32 | bike_frame | r2_ld | ours | 16 | 1 | -0.0027 | 0.0315 | 30.03 | -0.0028 |
| mbobj32 | bike_frame | r2_ld | ours | 64 | 1 | -0.0026 | 0.0194 | 34.26 | -0.0028 |
| mbobj32 | bike_frame | r4 | ours | 1 | 1 | -0.0031 | 0.1162 | 18.69 | -0.0033 |
| mbobj32 | bike_frame | r4 | ours | 4 | 1 | -0.0026 | 0.0593 | 24.54 | -0.0028 |
| mbobj32 | bike_frame | r4 | ours | 16 | 1 | -0.0026 | 0.0317 | 29.97 | -0.0028 |
| mbobj32 | bike_frame | r4 | ours | 64 | 1 | -0.0026 | 0.0194 | 34.26 | -0.0027 |
| mbobj32 | white_object | moment | ours | 1 | 1 | -0.0080 | 0.1149 | 18.79 | -0.0084 |
| mbobj32 | white_object | moment | ours | 4 | 1 | -0.0073 | 0.0583 | 24.69 | -0.0077 |
| mbobj32 | white_object | moment | ours | 16 | 1 | -0.0070 | 0.0306 | 30.27 | -0.0074 |
| mbobj32 | white_object | moment | ours | 64 | 1 | -0.0071 | 0.0173 | 35.25 | -0.0075 |
| mbobj32 | white_object | r1 | ours | 1 | 1 | -0.0070 | 0.1150 | 18.78 | -0.0073 |
| mbobj32 | white_object | r1 | ours | 4 | 1 | -0.0073 | 0.0584 | 24.67 | -0.0076 |
| mbobj32 | white_object | r1 | ours | 16 | 1 | -0.0069 | 0.0305 | 30.32 | -0.0073 |
| mbobj32 | white_object | r1 | ours | 64 | 1 | -0.0071 | 0.0173 | 35.25 | -0.0074 |
| mbobj32 | white_object | r2 | ours | 1 | 1 | -0.0070 | 0.1158 | 18.73 | -0.0073 |
| mbobj32 | white_object | r2 | ours | 4 | 1 | -0.0068 | 0.0591 | 24.57 | -0.0072 |
| mbobj32 | white_object | r2 | ours | 16 | 1 | -0.0069 | 0.0306 | 30.29 | -0.0073 |
| mbobj32 | white_object | r2 | ours | 64 | 1 | -0.0071 | 0.0173 | 35.24 | -0.0075 |
| mbobj32 | white_object | r2_ld | ours | 1 | 1 | -0.0082 | 0.1146 | 18.82 | -0.0087 |
| mbobj32 | white_object | r2_ld | ours | 4 | 1 | -0.0073 | 0.0589 | 24.60 | -0.0077 |
| mbobj32 | white_object | r2_ld | ours | 16 | 1 | -0.0071 | 0.0304 | 30.33 | -0.0074 |
| mbobj32 | white_object | r2_ld | ours | 64 | 1 | -0.0071 | 0.0174 | 35.17 | -0.0074 |
| mbobj32 | white_object | r4 | ours | 1 | 1 | -0.0081 | 0.1152 | 18.77 | -0.0083 |
| mbobj32 | white_object | r4 | ours | 4 | 1 | -0.0072 | 0.0587 | 24.63 | -0.0075 |
| mbobj32 | white_object | r4 | ours | 16 | 1 | -0.0073 | 0.0305 | 30.32 | -0.0076 |
| mbobj32 | white_object | r4 | ours | 64 | 1 | -0.0071 | 0.0173 | 35.25 | -0.0074 |
| pinhole | backrest | default | ours | 1 | 1 | -0.0051 | 0.0934 | 20.59 | -0.0052 |
| pinhole | backrest | default | ours | 4 | 1 | -0.0048 | 0.0477 | 26.44 | -0.0048 |
| pinhole | backrest | default | ours | 16 | 1 | -0.0048 | 0.0249 | 32.06 | -0.0049 |
| pinhole | backrest | default | ours | 64 | 1 | -0.0047 | 0.0145 | 36.75 | -0.0048 |
| pinhole | bike_frame | default | ours | 1 | 1 | -0.0028 | 0.1162 | 18.70 | -0.0031 |
| pinhole | bike_frame | default | ours | 4 | 1 | -0.0027 | 0.0594 | 24.53 | -0.0029 |
| pinhole | bike_frame | default | ours | 16 | 1 | -0.0026 | 0.0317 | 29.99 | -0.0027 |
| pinhole | bike_frame | default | ours | 64 | 1 | -0.0027 | 0.0194 | 34.25 | -0.0028 |
| pinhole | white_object | default | ours | 1 | 1 | -0.0079 | 0.1146 | 18.82 | -0.0083 |
| pinhole | white_object | default | ours | 4 | 1 | -0.0075 | 0.0588 | 24.62 | -0.0079 |
| pinhole | white_object | default | ours | 16 | 1 | -0.0073 | 0.0304 | 30.34 | -0.0076 |
| pinhole | white_object | default | ours | 64 | 1 | -0.0071 | 0.0173 | 35.23 | -0.0074 |
