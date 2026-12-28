#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <omp.h>
#include "gauss.h"
using namespace std;

// Случайная плотная матрица с диагональным преобладанием и правая часть b = A * (1,...,1).
// Точное решение известно: все элементы равны 1.
static void RandomDataInitialization(vector<double>& A, vector<double>& b, int Size)
{
    mt19937_64 gen(12345);
    uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t k = 0; k < (size_t)Size * Size; k++)
        A[k] = dist(gen);
    for (int i = 0; i < Size; i++)
        A[(size_t)i * Size + i] += Size;                // диагональное преобладание
    for (int i = 0; i < Size; i++)
    {
        double s = 0.0;
        for (int j = 0; j < Size; j++)
            s += A[(size_t)i * Size + j];
        b[i] = s;
    }
}

// Проверка результата по ИСХОДНЫМ матрице и вектору:
// относительная невязка и максимальное отклонение от точного решения (все единицы).
static void TestResult(const vector<double>& A0, const vector<double>& b0,
    const vector<double>& x, int Size, double& residual, double& maxErr)
{
    double normA = 0.0, normX = 0.0, normR = 0.0, normB = 0.0;
    maxErr = 0.0;
    for (int i = 0; i < Size; i++)
    {
        double s = 0.0, rowSum = 0.0;
        for (int j = 0; j < Size; j++)
        {
            double a = A0[(size_t)i * Size + j];
            s += a * x[j];
            rowSum += fabs(a);
        }
        normA = max(normA, rowSum);
        normR = max(normR, fabs(s - b0[i]));
        normB = max(normB, fabs(b0[i]));
        normX = max(normX, fabs(x[i]));
        maxErr = max(maxErr, fabs(x[i] - 1.0));
    }
    residual = normR / (normA * normX + normB);
}

struct Stat { double avg, mn, mx; };

int main()
{
    const vector<int> sizes = { 10, 100, 500, 1000, 1500, 2000, 2500, 3000 };

    int maxThreads = omp_get_max_threads();
    vector<int> threads;
    for (int t = 1; t < maxThreads; t *= 2) threads.push_back(t);
    threads.push_back(maxThreads);
    omp_set_dynamic(0);

    ofstream csv("results.csv");
    csv << "size;method;threads;runs;avg_s;min_s;max_s;speedup;max_error;residual\n";
    cout << fixed << setprecision(6);

    // Прогрев процессора
    {
        int n = 500;
        vector<double> A(n * n), b(n), x(n);
        RandomDataInitialization(A, b, n);
        SerialGauss(A.data(), b.data(), x.data(), n);
    }

    for (int Size : sizes)
    {
        vector<double> A0((size_t)Size * Size), b0(Size);
        RandomDataInitialization(A0, b0, Size);
        vector<double> A(A0.size()), b(Size), x(Size);

        // Число повторов: чем меньше задача, тем больше повторов
        double work = 2.0e8 / ((double)Size * Size * Size);
        int runs = (int)min(1000.0, max(2.0, work));

        // Один замер: копируем исходные данные (не входит во время), решаем, измеряем время
        auto runOnce = [&](bool parallel, double& residual, double& maxErr)
            {
                copy(A0.begin(), A0.end(), A.begin());
                copy(b0.begin(), b0.end(), b.begin());
                double t0 = omp_get_wtime();
                bool ok = parallel ? ParallelGauss(A.data(), b.data(), x.data(), Size)
                    : SerialGauss(A.data(), b.data(), x.data(), Size);
                double t = omp_get_wtime() - t0;
                if (!ok) { cout << "Singular matrix!\n"; exit(1); }
                TestResult(A0, b0, x, Size, residual, maxErr);
                return t;
            };
        auto measure = [&](bool parallel, double& residual, double& maxErr)
            {
                Stat s{ 0.0, 1e300, 0.0 };
                for (int r = 0; r < runs; r++)
                {
                    double t = runOnce(parallel, residual, maxErr);
                    s.avg += t;
                    s.mn = min(s.mn, t);
                    s.mx = max(s.mx, t);
                }
                s.avg /= runs;
                return s;
            };
        auto report = [&](const char* name, int thr, const Stat& s, double base,
            double residual, double maxErr)
            {
                double speedup = base / s.avg;
                cout << "n=" << setw(5) << Size << "  " << left << setw(9) << name << right
                    << " thr=" << setw(2) << thr << "  runs=" << setw(4) << runs
                    << "  avg=" << setw(10) << s.avg << " s"
                    << "  speedup=" << setprecision(2) << setw(5) << speedup << "x"
                    << "  err=" << scientific << setprecision(1) << maxErr
                    << " res=" << residual << fixed << setprecision(6) << "\n";
                csv << Size << ";" << name << ";" << thr << ";" << runs << ";" << s.avg << ";"
                    << s.mn << ";" << s.mx << ";" << speedup << ";" << maxErr << ";" << residual << "\n";
            };

        double res, err;
        Stat seq = measure(false, res, err);
        report("serial", 1, seq, seq.avg, res, err);

        for (int thr : threads)
        {
            omp_set_num_threads(thr);
            Stat par = measure(true, res, err);
            report("parallel", thr, par, seq.avg, res, err);
        }
        cout << "\n";
    }
    cout << "Results saved to results.csv\n";
    return 0;
}