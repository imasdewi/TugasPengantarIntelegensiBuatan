#include <iostream>
#include <cmath>
#include <iomanip> // Untuk merapikan desimal
#include <cstdlib> // Untuk random
#include <ctime>   // Untuk seed random

using namespace std;

// Fungsi Aktivasi Sigmoid
double activationSigmoid(double net) {
    return 1.0 / (1.0 + exp(-net));
}

int main() {
    srand(time(0)); // Seed untuk angka acak

    double x1, x2, target;
    
    cout << "=== PROGRAM ANN (BACKPROPAGATION) ===" << endl;
    cout << "Masukkan input x1 : "; cin >> x1;
    cout << "Masukkan input x2 : "; cin >> x2;
    cout << "Masukkan target   : "; cin >> target;

    // 1. Inisialisasi Bobot secara Acak (sesuai materi hal. 19)
    // Menghasilkan angka antara -0.5 sampai 0.5
    double w1 = ((double)rand() / RAND_MAX) - 0.5;
    double w2 = ((double)rand() / RAND_MAX) - 0.5;
    double bias = ((double)rand() / RAND_MAX) - 0.5;

    double learning_rate = 0.5; // Menaikkan sedikit agar lebih cepat belajar
    int max_epoch = 10;

    cout << fixed << setprecision(4); // Membatasi 4 angka di belakang koma
    cout << "\nBobot Awal -> w1: " << w1 << ", w2: " << w2 << ", bias: " << bias << endl;

    // --------- PROSES PELATIHAN ----------
    for(int i = 1; i <= max_epoch; i++) {

        // A. Feedforward
        // Menghitung Net (Sesuai materi hal. 11: F(x,W) = w1x1 + w2x2 + bias)
        double net = (x1 * w1) + (x2 * w2) + bias;
        double output = activationSigmoid(net);

        // B. Hitung Error
        double error = target - output;

        // C. Perubahan Bobot (Backpropagation)
        // Delta = error * f'(net) -> turunan sigmoid: output * (1 - output)
        double delta = error * output * (1.0 - output);

        // D. Update Bobot & Bias
        w1 += learning_rate * delta * x1;
        w2 += learning_rate * delta * x2;
        bias += learning_rate * delta;

        // Tampilkan Hasil (Sesuai format yang Anda minta)
        cout << "\nEpoch ke-" << i << endl;
        cout << "Output  : " << output << endl;
        cout << "Error   : " << error << endl;
        cout << "Bobot w1: " << w1 << endl;
        cout << "Bobot w2: " << w2 << endl;
        cout << "Bias    : " << bias << endl;
        cout << "-----------------------" << endl;

        // Jika error sudah sangat kecil (toleransi), bisa berhenti
        if (abs(error) < 0.001) {
            cout << "Pelatihan optimal tercapai." << endl;
            break;
        }
    }

    return 0;
}
