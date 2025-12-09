# 📘 Pembuatan Model Classification dan Object Detection Sederhana


## 📍 1. Apa yang dipahami

### **Tujuan**
- Memahami konsep dasar model CNN.
- Membangun model image classification sederhana.
- Membangun model object detection sederhana.

---

## 📍 2. Apa yang dipelajari

### **CNN (Convolutional Neural Network)**
CNN terdiri dari beberapa layer penting:
- **Conv2D** → mengambil fitur visual.
- **ReLU** → aktivasi non-linear.
- **MaxPooling** → mengurangi dimensi.
- **BatchNorm** → stabilisasi training.
- **Flatten & Linear** → pengambilan keputusan.
- **Softmax** → probabilitas kelas.

## 📍 3. Apa yang perlu dikembangkan

### Beberapa hal yang harus ditingkatkan dari hasil pembelajaran hari ini:

- Penyesuaian Arsitektur Model. Model perlu disesuaikan dengan kompleksitas dataset, ukuran gambar, dan jenis tugas.
-Pemahaman Mendalam Layer CNN. Memahami fungsi kernel, stride, padding, jumlah filter, dan dampaknya pada hasil training.
- Faktor yang Mempengaruhi Akurasi & Loss. Termasuk learning rate, batch size, augmentation, optimizers, dan regularization.
- Monitoring Training dengan Grafik. Melihat grafik loss/accuracy untuk mendeteksi Overfitting, Underfitting, Training tidak stabil, Learning rate tidak sesuai