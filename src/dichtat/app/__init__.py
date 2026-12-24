"""Ứng dụng Dịch Tất (giao diện, các chế độ dịch)."""

import os

# Phép nhân ma trận của numpy (OpenBLAS) chỉ dùng 1 luồng: bản dịch nháp đọc web (model dịch
# Firefox chạy bằng numpy) với 8 luồng làm CPU laptop 94-100% mà còn chậm hơn 1 luồng (đo 24/12:
# 6 khối chữ 1,30 s với 1 luồng, 1,03 s với 8 luồng nhưng tốn gần 4 nhân). Phải đặt trước khi
# numpy được nạp; phần khác của app không dựa vào nhân ma trận nhiều luồng.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
