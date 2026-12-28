#include <cmath>
#include <vector>
#include "gauss.h"

// Поиск ведущей строки: среди ещё не использованных строк берём ту,
// у которой максимален модуль элемента в столбце Iter.
static int FindPivotRow(const double* pMatrix, const int* pPivotIter, int Size, int Iter)
{
    int PivotRow = -1;
    double MaxValue = 0.0;          // в методичке здесь int: это ошибка (значение обрезается)
    for (int i = 0; i < Size; i++)
    {
        double v = std::fabs(pMatrix[(size_t)i * Size + Iter]);
        if (pPivotIter[i] == -1 && v > MaxValue)
        {
            PivotRow = i;
            MaxValue = v;
        }
    }
    return PivotRow;
}

// Исключение неизвестной Iter из всех ещё не использованных строк
static void ColumnElimination(double* pMatrix, double* pVector, const int* pPivotIter,
    int Pivot, int Iter, int Size)
{
    const double* pivotRow = pMatrix + (size_t)Pivot * Size;
    const double PivotValue = pivotRow[Iter];
    const double pivotB = pVector[Pivot];

    for (int i = 0; i < Size; i++)
    {
        if (pPivotIter[i] == -1)
        {
            double* row = pMatrix + (size_t)i * Size;
            double PivotFactor = row[Iter] / PivotValue;
            for (int j = Iter; j < Size; j++)
                row[j] -= PivotFactor * pivotRow[j];
            pVector[i] -= PivotFactor * pivotB;
        }
    }
}

// Прямой ход
static bool GaussianElimination(double* pMatrix, double* pVector,
    int* pPivotPos, int* pPivotIter, int Size)
{
    for (int Iter = 0; Iter < Size; Iter++)
    {
        int PivotRow = FindPivotRow(pMatrix, pPivotIter, Size, Iter);
        if (PivotRow < 0) return false;                 // все кандидаты равны нулю
        pPivotPos[Iter] = PivotRow;
        pPivotIter[PivotRow] = Iter;
        ColumnElimination(pMatrix, pVector, pPivotIter, PivotRow, Iter, Size);
    }
    return true;
}

// Обратный ход
static void BackSubstitution(double* pMatrix, double* pVector, double* pResult,
    const int* pPivotPos, int Size)
{
    for (int i = Size - 1; i >= 0; i--)
    {
        int RowIndex = pPivotPos[i];
        pResult[i] = pVector[RowIndex] / pMatrix[(size_t)RowIndex * Size + i];
        for (int j = 0; j < i; j++)
        {
            int Row = pPivotPos[j];
            pVector[Row] -= pMatrix[(size_t)Row * Size + i] * pResult[i];
            pMatrix[(size_t)Row * Size + i] = 0;
        }
    }
}

bool SerialGauss(double* pMatrix, double* pVector, double* pResult, int Size)
{
    std::vector<int> pivotPos(Size), pivotIter(Size, -1);
    if (!GaussianElimination(pMatrix, pVector, pivotPos.data(), pivotIter.data(), Size))
        return false;
    BackSubstitution(pMatrix, pVector, pResult, pivotPos.data(), Size);
    return true;
}