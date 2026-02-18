# -*- coding: utf-8 -*-
"""
Created on Mon Jan 26 13:37:33 2026

@author: Денис
"""

# ============================================
# ИМПОРТ БИБЛИОТЕК
# ============================================
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import glob
import os

# ============================================
# НАСТРОЙКА ПУТЕЙ
# ============================================
input_folder = "D:/BINP/NV/+100 mcm"  # папка с исходными изображениями
output_folder = "D:/BINP/NV/+100 mcm/results"  # папка для результатов

# Создание папки для результатов, если её нет
os.makedirs(output_folder, exist_ok=True)

# ============================================
# СОЗДАНИЕ ФАЙЛА ДЛЯ РЕЗУЛЬТАТОВ
# ============================================
# Создаем один общий файл для всех центроидов
centroids_file_path = os.path.join(output_folder, "centroids.txt")

# Открываем файл для записи (режим 'w' создает новый файл или перезаписывает существующий)
with open(centroids_file_path, 'w', encoding='utf-8') as f:
    f.write("")  # Просто создаем пустой файл

# ============================================
# РЕКУРСИВНЫЙ ПОИСК ИЗОБРАЖЕНИЙ
# ============================================
pattern = os.path.join(input_folder, "**", "*.bmp")
image_files = glob.glob(pattern, recursive=True)

if not image_files:
    print(f"Не найдено ни одного .bmp файла в папке: {input_folder}")
    sys.exit()

print(f"Найдено изображений: {len(image_files)}")

# ============================================
# ПЕРЕМЕННАЯ ДЛЯ ОТСЛЕЖИВАНИЯ ТЕКУЩЕЙ ПАПКИ
# ============================================
current_folder = None
is_first_file = True

# ============================================
# ОБРАБОТКА КАЖДОГО ИЗОБРАЖЕНИЯ
# ============================================
for image_path in image_files:
    try:
        # Получаем информацию о папке файла
        image_dir = os.path.dirname(image_path)
        
        # Если папка изменилась или это первое изображение
        if image_dir != current_folder:
            current_folder = image_dir
            
            # Открываем файл в режиме 'a' (добавление)
            with open(centroids_file_path, 'a', encoding='utf-8') as f:
                # Если это не первая запись, добавляем пустую строку перед новой папкой
                if not is_first_file:
                    f.write("\n")
                f.write(f"{current_folder}\n")
        
        # Получаем имя файла
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        
        # Чтение изображения
        image_original = cv2.imread(image_path, 0)
        ret, image = cv2.threshold(image_original, 51, 255, cv2.THRESH_TOZERO)
        
        if image is None:
            print(f"Ошибка: не удалось открыть {base_name}")
            continue
        
        # Вычисление центроида
        x, y = image_original.shape
        moments = cv2.moments(image)
        
        if moments['m00'] == 0:
            print(f"Предупреждение: {base_name} пустое (нулевая интенсивность)")
            continue
        
        centroid_x = moments['m10'] / moments['m00']
        centroid_y = moments['m01'] / moments['m00']
        
        # Запись координат в файл
        with open(centroids_file_path, 'a', encoding='utf-8') as f:
            f.write(f"{centroid_x}\t{centroid_y}\n")
        
        # Отмечаем, что это уже не первое изображение
        is_first_file = False
        
        print(f"Обработано: {base_name}")

        # ============================================
        # ВИЗУАЛИЗАЦИЯ ЦЕНТРОИДА НА ИЗОБРАЖЕНИИ
        # ============================================

        # Преобразование черно-белого изображения в цветное для рисования цветных линий
        image_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # Получение размеров изображения
        height, width = image.shape

        # Рисование горизонтальной линии (синего цвета) через центроид по Y
        cv2.line(image_color, (0, int(centroid_y)), (width, int(centroid_y)), (0, 0, 255), 5)

        # Рисование вертикальной линии (зелёного цвета) через центроид по X
        cv2.line(image_color, (int(centroid_x), 0), (int(centroid_x), height), (0, 0, 255), 5)

        # Сохранение изображения с линиями
        output_image_path = os.path.join(output_folder, f"{base_name}_centroid.tiff")
        cv2.imwrite(output_image_path, image_color)

        # ============================================
        # ПОСТРОЕНИЕ ПРОФИЛЕЙ ИНТЕНСИВНОСТИ
        # ============================================

        # Создание фигуры для графиков с использованием GridSpec
        fig = plt.figure(figsize=(8, 6), constrained_layout=True)
        gs = GridSpec(ncols=2, nrows=2,
                      width_ratios=[3, 12],
                      height_ratios=[4, 16],
                      wspace=0.1, hspace=0.1,
                      figure=fig)

        # Исходное изображение с центроидом
        ax1 = fig.add_subplot(gs[1, 1])
        ax1.imshow(image_color)
        ax1.axis('off')

        # Профиль интенсивности по горизонтальной линии
        horizontal_profile = image[int(centroid_y), :]
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.margins(x=0.02, y=0.05)
        ax2.plot(horizontal_profile, color='green', linewidth=2)
        ax2.set_title('Пиксели по X', fontsize=8, fontweight='bold', pad=10)
        ax2.set_ylabel('Интенсивность', fontsize=8, fontweight='bold')
        ax2.tick_params(axis='both', which='major', labelsize=8)
        ax2.set_xticks(np.linspace(0, y, 11))
        ax2.set_yticks(np.linspace(0, 255, 6))

        # Профиль интенсивности по вертикальной линии
        vertical_profile = image[:, int(centroid_x)]
        y_positions = np.arange(height)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.margins(x=0.05, y=0.02)
        ax3.plot(vertical_profile, y_positions, color='green', linewidth=2)
        ax3.invert_xaxis()
        ax3.invert_yaxis()
        ax3.set_xlabel('Интенсивность', fontsize=8, fontweight='bold')
        ax3.set_ylabel('Пиксели по Y', fontsize=8, fontweight='bold')
        ax3.tick_params(axis='both', which='major', labelsize=8)
        ax3.set_xticks(np.linspace(0, 255, 6))
        ax3.set_yticks(np.linspace(0, x, 11))
    
        # Найденные координаты центроида
        ax4 = fig.add_subplot(gs[0, 0])
        ax4.axis('off')
        text_content = f"Центроид:\nX = {centroid_x:.3f} px\nY = {centroid_y:.3f} px\n\n"
        text_content += f"Размеры:\n{width} × {height} px"
        #text_content += f"Относительно:\nX = {centroid_x/width*100:.1f}%\nY = {centroid_y/height*100:.1f}%"
        ax4.text(0.5, 0.5,  # координаты текста (относительные, от 0 до 1)
                 text_content,
                 transform=ax4.transAxes,  # используем координаты осей
                 fontsize=10,
                 verticalalignment='center',  # выравнивание по вертикали
                 horizontalalignment='center',  # выравнивание по горизонтали
                 bbox=dict(boxstyle='round',  # стиль рамки: 'round' - скругленная
                           facecolor='lightblue',  # цвет фона
                           alpha=0.8,  # прозрачность
                           edgecolor='navy',  # цвет рамки
                           linewidth=2))  # толщина рамки


        # Сохранение графика профилей
        profile_image_path = os.path.join(output_folder, f"{base_name}_profile.tiff")
        plt.savefig(profile_image_path, dpi=150)
        plt.close()

    # ============================================
    # ВЫВОД ИНФОРМАЦИИ ОБ ОБРАБОТКЕ
    # ============================================
    except Exception as e:
        print(f"Ошибка при обработке {image_path}: {str(e)}")
        continue

# ============================================
# ЗАВЕРШЕНИЕ РАБОТЫ ПРОГРАММЫ
# ============================================
print(f"\nОбработка завершена!")
print(f"Результаты сохранены в: {centroids_file_path}")