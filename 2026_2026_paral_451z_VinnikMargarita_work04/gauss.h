#pragma once

// Решение системы A*x = b методом Гаусса с выбором ведущего элемента по столбцу.
// Матрица хранится построчно в одномерном массиве: элемент (i, j) имеет индекс i*Size + j.
// Обе функции ИЗМЕНЯЮТ pMatrix и pVector. Возвращают false, если система вырождена.
bool SerialGauss(double* pMatrix, double* pVector, double* pResult, int Size);
bool ParallelGauss(double* pMatrix, double* pVector, double* pResult, int Size);