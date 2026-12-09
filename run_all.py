"""Chạy toàn bộ thực nghiệm của tiểu luận theo đúng thứ tự.

Cách dùng (mở cửa sổ dòng lệnh tại thư mục này):
    python run_all.py           # chạy đầy đủ như trong tiểu luận (khoảng 45–70 phút)
    python run_all.py --nhanh   # chạy thử nhanh (khoảng 15–25 phút): TN1 chỉ lặp 1 lần chia dữ liệu
"""
import os, sys, time, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ('prepare.py', 'Bước 0 – Làm sạch dữ liệu, thống kê, chia tập'),
    ('exp1.py', 'Thực nghiệm 1 – So sánh 5 mô hình (lâu nhất, do MLP)'),
    ('exp2.py', 'Thực nghiệm 2 – Đề bài mới và mô hình sinh mới'),
    ('exp3.py', 'Thực nghiệm 3 – Tấn công làm giả và phòng thủ'),
    ('exp3b.py', 'Thực nghiệm 3 (bổ sung) – TF-IDF mức từ và mức ký tự'),
    ('exp4.py', 'Thực nghiệm 4 – Nhân hóa bằng LLM khác'),
    ('exp5.py', 'Thực nghiệm phụ – Ảnh hưởng của độ dài'),
    ('figures.py', 'Vẽ hình vào thư mục figs/'),
]

env = dict(os.environ, PYTHONIOENCODING='utf-8')
if '--nhanh' in sys.argv:
    env['NHANH'] = '1'
    print('*** CHẾ ĐỘ NHANH: Thực nghiệm 1 chỉ lặp 1 lần chia dữ liệu (Bảng 6.4 sẽ khác tiểu luận) ***')

t_all = time.time()
for script, title in STEPS:
    print('\n' + '=' * 70 + f'\n{title}  ({script})\n' + '=' * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE, env=env)
    if r.returncode != 0:
        print(f'\n!!! {script} bị lỗi (mã {r.returncode}). Dừng lại – xem thông báo lỗi ở trên.')
        sys.exit(r.returncode)
    print(f'-> xong sau {time.time() - t0:.0f} giây', flush=True)
print(f'\nHOÀN TẤT sau {(time.time() - t_all) / 60:.1f} phút. Kết quả trong thư mục results/, hình trong thư mục figs/.')
