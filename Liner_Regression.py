# -*- coding: utf-8 -*-
"""
Created on Wed Jan 28 17:41:50 2026

@author: Денис
"""

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import sys

select = 'X_+100'
dot_offset = 1
bar_offset = 0
ax4_loc = 'upper left'

data_path = 'D:/BINP/data_files/'
file_name = f'NV_{select}.txt'
image_path = 'D:/BINP/plots/'
image_format = 'tiff'
image_name = f'{file_name[:-4]}.{image_format}'

print(f'Чтение данных из файла {file_name} в директории {data_path}')

try:
    data = pd.read_csv(data_path + file_name, sep='\n', header=None, encoding='utf-8')
    print(f'Данные успешно загружены из файла {file_name}')
except FileNotFoundError:
    (f'Файл {file_name} не найден! Проверьте путь {data_path}')
    sys.exit(1)
    
except Exception as e:
    print(f'Ошибка при чтении файла: {e}')
    sys.exit(2)

step = int(select[3:])
x = np.arange(step * 0, step * 11, step)
y = np.reshape(data.values, -1, order='C')

df1 = pd.DataFrame({'Смещение, μm': x, 'Центроид, px': y})
print(df1.to_string(index=False, justify='right', float_format="%.4f", col_space=15))

slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

print(f'Коэффициент наклона прямой k: {slope:.4f} px/μm')
print(f'Коэффициент пересечения прямой b: {intercept:.4f} px')
print(f'Коэффициент корреляции Пирсона R²: {r_value**2:.6f}')
print(f'p-значение для гипотезы о нулевом наклоне p: {p_value:.4e}')
print(f'Стандартная ошибка наклона прямой σ(k): {std_err:.4e} px')

resolution = 1 / slope
resolution_std = resolution * (std_err / slope) 

print(f'Размерешение установки k⁻¹: {resolution:.4f} μm/px')
print(f'Стандартное отклонение разрешения установки σ(k⁻¹): {resolution_std:.4f} μm')

y_pred = x * slope + intercept
deviation_px = y - y_pred
deviation_mcm = deviation_px * resolution

df2 = pd.DataFrame({'Реальное, px': y, 'Ожидамемое, px': y_pred,
                    'Отклонение, px': deviation_px, 'Отклонение, μm': deviation_mcm})
print(df2.to_string(index=False, justify='right', float_format="%.4f", col_space=18))

measured_shift_px = y - y[0]
measured_shift_mcm = measured_shift_px * resolution
shift_deviation_mcm = measured_shift_mcm - x 

df3 = pd.DataFrame({'Смещение, px': measured_shift_px,
                    'Смещение, μm': measured_shift_mcm,})
print(df3.to_string(index=False, justify='right', float_format="%.4f", col_space=15))

step_sizes_mcm = []
for i in range(1, len(measured_shift_mcm)):
    step_size = measured_shift_mcm[i] - measured_shift_mcm[i-1]
    step_sizes_mcm.append(step_size)

step_errors = np.array([step_size - step for step_size in step_sizes_mcm])

df4 = pd.DataFrame({'Шаги, μm': step_sizes_mcm,
                    'Отклонение, μm': step_errors})
print(df4.to_string(index=False, justify='right', float_format="%.4f", col_space=15))

centroid_std_px = deviation_px.std()
centroid_std_mcm = deviation_mcm.std()
max_centroid_dev_px = abs(deviation_px).max()
max_centroid_dev_mcm = abs(deviation_mcm).max()

print(f'Максимальное отклонение: {max_centroid_dev_px:.4f} px')
print(f'СКО определения центроида: {centroid_std_px:.4f} px')
print(f'Максимальное отклонение: {max_centroid_dev_mcm:.4f} μm')
print(f'СКО определения центроида: {centroid_std_mcm:.4f} μm')

step_std = np.std(step_errors)
mean_step = np.mean(step_sizes_mcm)
mean_step_error = np.mean(step_errors)
max_step_error = max(abs(step_errors))
relative_step_error = (step_std / step) * 100

print(f'СКО погрешности шага: {step_std:.4f} μm')
print(f'Средний фактический шаг: {mean_step:.4f} μm')
print(f'Средняя погрешность шага: {mean_step_error:.4f} μm')
print(f'Максимальная погрешность шага: {max_step_error:.4f} μm')
print(f'Относительная погрешность шага: {relative_step_error:.4f}%')

cumulative_error = np.cumsum(deviation_mcm)
relative_cumulative_error = (cumulative_error[-1] / x[-1]) * 100

print(f'Наколпенная погрешность шага: {cumulative_error[-1]:.4e} μm')
print(f'Относительная накопленная погрешность шага: {relative_cumulative_error:.4e}%')

position_accuracy = 3 * centroid_std_mcm
relative_position_accuracy = (position_accuracy / step) * 100
position_treshold = 3 * centroid_std_mcm
system_linearity = r_value**2 * 100

print(f'Точность позиционирования ±3σ: {position_accuracy:.4f} μm')
print(f'Относительная ошибка позиционирования: {relative_position_accuracy:.4f}%')
print(f'Предел обнаружения движения: {position_treshold:.4f} μm')
print(f'Линейность системы R² в процентах: {system_linearity:.4f}%')

relative_to_step = (centroid_std_mcm / step) * 100
relative_in_pixel = centroid_std_px * 100

print(f'Относительная ошибка СКО центроида к шагу {step} μm: {relative_to_step:.4f}%')
print(f'Относительная ошибка СКО центроида к пикселю: {relative_in_pixel:.4f}%')

relative_centoid_to_steps=[]
for i in range(0, len(step_sizes_mcm)):
    centroid_to_step = (centroid_std_mcm / step_sizes_mcm[i]) * 100
    relative_centoid_to_steps.append(centroid_to_step)

df5 = pd.DataFrame({'Шаги, μm': step_sizes_mcm,
                    'Отн. ошибка центроида, %': relative_centoid_to_steps})
print(df5.to_string(index=False, justify='right', float_format="%.4f", col_space=15))

fig = plt.figure(figsize=(10.5, 7.5), constrained_layout=True)
gs = GridSpec(ncols=2, nrows=2,
              width_ratios=[1, 1],
              height_ratios=[1, 1],
              wspace=0.1, hspace=0.1,
              figure=fig)

ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(x, y, label='Экспериментальные данные', color='blue', s=60, alpha=0.7)
ax1.plot(x, y_pred, label=f'Линейная аппроксимация\ny = {slope:.4f}x + {intercept:.4f}', 
         color='red', linewidth=2)
ax1.set_xlabel('Смещение, μm', fontsize=12)
ax1.set_ylabel('Центроид, px', fontsize=12)
ax1.set_title(f'Зависимость координаты {select[:1]} центроида от смещения', fontsize=10, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=10)
ax1.text(0.02, 0.98, f'R² = {r_value**2:.6f}\nРазрешение: {resolution:.4f} μm/px',
         transform=ax1.transAxes, fontsize=10, verticalalignment='top',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax2 = fig.add_subplot(gs[0, 1])
bars = ax2.bar(range(len(x)), deviation_mcm, color='green', alpha=0.7)
ax2.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
ax2.axhline(y=centroid_std_mcm, color='blue', linestyle='-.', linewidth=2,
            alpha=0.7, label=f'±1σ ({centroid_std_mcm:.4f} μm)')
ax2.axhline(y=-centroid_std_mcm, color='blue', linestyle='-.', linewidth=2, alpha=0.7)
ax2.set_xlabel('Номер измерения', fontsize=12)
ax2.set_ylabel('Отклонение от тренда, μm', fontsize=12)
ax2.set_title(f'Отклонения экспериментальных точек от прямой', 
              fontsize=10, fontweight='bold')
ax2.grid(True, alpha=0.3, axis='y')
ax2.legend(loc='best', fontsize=10, edgecolor='black')

for i, bar in enumerate(bars):
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*bar_offset,
             f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top',
             fontsize=7, fontweight='bold')

ax3 = fig.add_subplot(gs[1, 0])
step_indices = range(1, len(step_errors)+1)
bars3 = ax3.bar(step_indices, step_errors, color='orange', alpha=0.7)
ax3.axhline(y=0, color='red', linestyle='--', alpha=0.7, linewidth=2)
ax3.axhline(y=step_std, color='green', linestyle='-.', linewidth=2,
            alpha=0.7, label=f'±1σ ({step_std:.4f} μm)')
ax3.axhline(y=-step_std, color='green', linestyle='-.', linewidth=2, alpha=0.7)
ax3.set_xlabel('Номер шага', fontsize=12)
ax3.set_ylabel('Погрешность шага, μm', fontsize=12)
ax3.set_title(f'Погрешность шагового двигателя, Среднее = {mean_step_error:.4f} μm', 
              fontsize=10, fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')
ax3.legend(loc='best', fontsize=10, edgecolor='black')

for i, bar in enumerate(bars3):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + np.sign(height)*bar_offset,
             f'{height:.3f}', ha='center', va='bottom' if height > 0 else 'top',
             fontsize=7, fontweight='bold')

ax3.set_xticks(step_indices)

ax4 = fig.add_subplot(gs[1, 1])
ax4.plot(x, cumulative_error, marker='o', color='olive', linewidth=2, markersize=8, 
         label='Накопл. погрешность')
ax4.fill_between(x, -centroid_std_mcm*3, centroid_std_mcm*3, alpha=0.2, color='gray',
                 label='±3σ область')
ax4.axhline(y=0, color='red', linestyle='--', alpha=0.5, linewidth=2)
ax4.set_xlabel('Смещение, μm', fontsize=12)
ax4.set_ylabel('Накопленная погрешность, μm', fontsize=12)
ax4.set_title(f'Накопленная погрешность позиционирования',
              fontsize=10, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.legend(loc=ax4_loc, fontsize=8, edgecolor='black')

for i, (xi, yi) in enumerate(zip(x, cumulative_error)):
    ax4.text(xi, yi + np.sign(yi)*dot_offset, f'{yi:.3f}', ha='center',
             va='bottom' if yi > 0 else 'top', fontsize=7, fontweight='bold')

try:
    plt.savefig(f'{image_path}{image_name}', dpi=150)
    print(f'График {image_name} успешно сохранён в {image_path}')
except Exception as e:
    print(f'Ошибка сохранениф графика: {e}')
    sys.exit(1)

plt.close()