# -*- coding: utf-8 -*-
"""
Created on Wed Feb 11 13:43:02 2026

@author: Денис
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

image_names = {"Y": 'YaG-Ce 20k', "M": 'Memrane-Y 350k'}
choice = input("Введите 'Y' для выбора YaG-Ce 20k или 'M' для выбора Memrane-Y 350k: ")
if (choice != "Y" or "M"):
    print(f'Ошибка! Вы ввели "{choice}", проверьте правильность написания!')
else:
    img_name = image_names[choice]

image_read_folder = 'D:/BINP/'
read_format = 'bmp'
image_path = f'{image_read_folder}{img_name}.{read_format}'

save_format = 'tiff'
image_save_folder = f'{image_read_folder}12.02_result/'
image_save_name = f'{image_save_folder}{img_name}_res.{save_format}'

if (img_name == image_names["Y"]):
    read_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    crop = [360, 710, 825, 1175]
    img = read_image[crop[0]:crop[1], crop[2]:crop[3]]
elif (img_name == image_names["M"]):
    read_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    crop = [310, 760, 760, 1210]
    img = read_image[crop[0]:crop[1], crop[2]:crop[3]]

img_width, img_height = img.shape

img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
img_contour = img_color.copy()
img_rect = img_color.copy()
img_center = img_color.copy()
img_lines = img_color.copy()

moments = cv2.moments(img)

if moments['m00'] == 0:
    print(f'Изображение {image_path} пустое! Нулевая интенсивность')

centroid_x = moments['m10'] / moments['m00']
centroid_y = moments['m01'] / moments['m00']

fig = plt.figure(figsize=(6, 4), constrained_layout=True)

gs = GridSpec(nrows=2, ncols=3,
              height_ratios=[1, 1],
              width_ratios=[1, 1, 1],
              wspace=0.1, hspace=0.1,
              figure=fig)

ax1 = fig.add_subplot(gs[0, 0])
ax1.imshow(img, cmap='gray')
ax1.set_title("Обрезанное изображение", fontsize=8, fontweight='bold')
ax1.axis('off')

lw_t = {f'{image_names["Y"]}': 75, f'{image_names["M"]}': 26}
up_t = 255

l_thick = {f'{image_names["Y"]}': 2, f'{image_names["M"]}': 3}

ret, thresh = cv2.threshold(img, lw_t[img_name], up_t, cv2.THRESH_BINARY)

ax2 = fig.add_subplot(gs[0, 1])
ax2.imshow(thresh, cmap='gray')
ax2.set_title("Бинаризированное изорбажение", fontsize=8, fontweight='bold')
#ax2.set_title(f'Бинаризированное изорбажение, L:{lw_t[img_name]}, U:{up_t}',
#              fontsize=8, fontweight='bold')
ax2.axis('off')

contours, hierarchy = cv2.findContours(thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(img_contour, contours=contours, contourIdx=-1,
                 color=(255, 0, 0), thickness=2, lineType=cv2.LINE_8)

ax3 = fig.add_subplot(gs[1, 0])
ax3.imshow(img_contour)
ax3.set_title("Контур свечения алмаза", fontsize=8, fontweight='bold')
ax3.axis('off')

if len(contours) > 0:
    max_contour2 = max(contours, key=cv2.contourArea)
    
    rect = cv2.minAreaRect(max_contour2)
    box = cv2.boxPoints(rect)
    box = box.astype(np.int32)
    
    cv2.drawContours(img_rect, [box], 0, (0, 255, 0), 3)
    
    cv2.drawContours(img_rect, contours=contours, contourIdx=-1,
                     color=(255, 0, 0), thickness=2, lineType=cv2.LINE_8)

ax4 = fig.add_subplot(gs[1, 1])
ax4.imshow(img_rect)
ax4.set_title("Описывающий прямоугольник", fontsize=8, fontweight='bold')
ax4.axis('off')

(rect_center_x, rect_center_y), (rect_width, rect_height), rect_angle = rect

cv2.line(img_center, (0, int(centroid_y)),
         (img_width, int(centroid_y)), (255, 255, 0), l_thick[img_name])
cv2.line(img_center, (int(centroid_x), 0),
         (int(centroid_x), img_height), (255, 255, 0), l_thick[img_name])

cv2.line(img_center, (0, int(rect_center_y)),
         (img_width, int(rect_center_y)), (0, 255, 0), l_thick[img_name])
cv2.line(img_center, (int(rect_center_x), 0),
         (int(rect_center_x), img_height), (0, 255, 0), l_thick[img_name])

ax5 = fig.add_subplot(gs[0, 2])
ax5.imshow(img_center)
ax5.set_title("Центроиды", fontsize=8, fontweight='bold')
ax5.axis('off')

cv2.line(img_center, (0, int(rect_center_y)),
         (img_width, int(rect_center_y)), (0, 255, 0), 3)
cv2.line(img_center, (int(rect_center_x), 0),
         (int(rect_center_x), img_height), (0, 255, 0), 3)

offset = 20
slices = [int(centroid_y) - offset, int(centroid_y) + offset,
          int(centroid_x) - offset, int(centroid_x) + offset]

cv2.line(img_lines, (0, int(centroid_y)),
         (img_width, int(centroid_y)), (255, 255, 0), 1)
cv2.line(img_lines, (int(centroid_x), 0),
         (int(centroid_x), img_height), (255, 255, 0), 1)

cv2.line(img_lines, (0, int(rect_center_y)),
         (img_width, int(rect_center_y)), (0, 255, 0), 1)
cv2.line(img_lines, (int(rect_center_x), 0),
         (int(rect_center_x), img_height), (0, 255, 0), 1)

img_zoom = img_lines[slices[0]:slices[1], slices[2]:slices[3]].copy()

ax6 = fig.add_subplot(gs[1, 2])
ax6.imshow(img_zoom)
ax6.set_title("Центроиды (Zoom-In)", fontsize=8, fontweight='bold')
ax6.axis('off')

plt.savefig(image_save_name, dpi=150)
plt.show()

print(f'Область интереса: [{crop[0]}:{crop[1]}, {crop[2]}:{crop[3]}]')
print(f'Размеры изображения, px: {img_width} x {img_height}')
print(f'По контуру изображения "{image_path}" найден описывающий алмаз прямоугольник')
print(f"Размеры прямоугольника: {rect_width:.4f} x {rect_height:.4f}")
print(f"Угол поворота прямоугольника: {rect_angle:.4f}°")
print(f'Центр прямоугольника, px: ({rect_center_x:.4f}, {rect_center_y:.4f})')
print(f'Программный центроид, px: ({centroid_x:.4f}, {centroid_y:.4f})')

dif_x = centroid_x - rect_center_x
dif_y = centroid_y - rect_center_y

print(f'Абсолютная разница найденных центроидов, px: ({dif_x:.4f}, {dif_y:.4f})')

rel_dif_x = abs(dif_x / rect_width * 100)
rel_dif_y = abs(dif_y / rect_height * 100)

print(f'Относительная разница найденных центроидов: ({rel_dif_x:.4f}%, {rel_dif_y:.4f}%)')