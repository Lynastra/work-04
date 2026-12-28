#include <cmath>
#include <vector>
#include <omp.h>
#include "gauss.h"

// "Локальная" ведущая строка потока
struct ThreadPivotRow
{
    int PivotRow;
    double MaxValue;
};

// Поиск глобальной ведущей строки: каждый поток ищет максимум в своей части,
// затем потоки по очереди (critical) сравнивают свои результаты.
static int ParallelFindPivotRow(const double* pMatrix, const int* pPivotIter, int Size, int Iter)
{
    int PivotRow = -1;
    double MaxValue = 0.0;

#pragma omp parallel
    {
        ThreadPivotRow local;
        local.MaxValue = 0.0;
        local.PivotRow = -1;

#pragma omp for nowait
        for (int i = 0; i < Size; i++)
        {
            double v = std::fabs(pMatrix[(size_t)i * Size + Iter]);
            if (pPivotIter[i] == -1 && v > local.MaxValue)
            {
                local.PivotRow = i;
                local.MaxValue = v;
            }
        }

        // В методичке эта секция по ошибке оказалась ЗА скобкой параллельной области
#pragma omp critical
        {
            if (local.MaxValue > MaxValue)
            {
                MaxValue = local.MaxValue;
                PivotRow = local.PivotRow;
            }
        }
    }
    return PivotRow;
}

// Параллельное исключение неизвестной: строки независимы
static void ParallelColumnElimination(double* pMatrix, double* pVector, const int* pPivotIter,
    int Pivot, int Iter, int Size)
{
    const double* pivotRow = pMatrix + (size_t)Pivot * Size;
    const double PivotValue = pivotRow[Iter];
    const double pivotB = pVector[Pivot];

#pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < Size; i++)
    {
        if (pPivotIter[i] == -1)
        {
            double* row = pMatrix + (size_t)i * Size;
            double PivotFactor = row[Iter] / PivotValue;   // объявлена внутри цикла: private
            for (int j = Iter; j < Size; j++)
                row[j] -= PivotFactor * pivotRow[j];
            pVector[i] -= PivotFactor * pivotB;
        }
    }
}

static bool ParallelGaussianElimination(double* pMatrix, double* pVector,
    int* pPivotPos, int* pPivotIter, int Size)
{
    for (int Iter = 0; Iter < Size; Iter++)
    {
        int PivotRow = ParallelFindPivotRow(pMatrix, pPivotIter, Size, Iter);
        if (PivotRow < 0) return false;
        pPivotPos[Iter] = PivotRow;
        pPivotIter[PivotRow] = Iter;
        ParallelColumnElimination(pMatrix, pVector, pPivotIter, PivotRow, Iter, Size);
    }
    return true;
}

// Обратный ход: итерации внутреннего цикла касаются разных строк, поэтому независимы
static void ParallelBackSubstitution(double* pMatrix, double* pVector, double* pResult,
    const int* pPivotPos, int Size)
{
    for (int i = Size - 1; i >= 0; i--)
    {
        int RowIndex = pPivotPos[i];
        pResult[i] = pVector[RowIndex] / pMatrix[(size_t)RowIndex * Size + i];

#pragma omp parallel for
        for (int j = 0; j < i; j++)
        {
            int Row = pPivotPos[j];                         // объявлена внутри: private
            pVector[Row] -= pMatrix[(size_t)Row * Size + i] * pResult[i];
            pMatrix[(size_t)Row * Size + i] = 0;
        }
    }
}

bool ParallelGauss(double* pMatrix, double* pVector, double* pResult, int Size)
{
    std::vector<int> pivotPos(Size), pivotIter(Size, -1);
    if (!ParallelGaussianElimination(pMatrix, pVector, pivotPos.data(), pivotIter.data(), Size))
        return false;
    ParallelBackSubstitution(pMatrix, pVector, pResult, pivotPos.data(), Size);
    return true;
}