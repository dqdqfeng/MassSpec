#include <vector>
#include <set>
#include <map>
#include <tuple>
#include <queue>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <iostream>

#include <Eigen/Dense>

using namespace std;

void do_inverse_(int n, double* mat)
{
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>> _mat(mat, n, n);
    _mat = _mat.inverse();
}

void calc_resistance_distance(int n, long long* adj, float* res_pos)
{
    double* mat = new double[n * n];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            mat[i * n + j] = 1.0 / n - adj[i * n + j];
        for (int j = 0; j < n; j++)
            mat[i * n + i] += adj[i * n + j];
    }
    do_inverse_(n, mat);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            if (i != j)
                mat[i * n + j] = mat[i * n + i] + mat[j * n + j] - 2.0 * mat[i * n + j];
    for (int i = 0; i < n; i++)
        mat[i * n + i] = 0.0;
    copy(mat, mat + n * n, res_pos);
    delete[] mat;
}

int main()
{
    int n = 4;
    vector<pair<int, int>> edges{{0, 1}, {1, 2}, {2, 0}, {2, 3}};
    long long* adj = new long long[n * n];
    float* res_pos = new float[n * n];

    for (auto [u, v] : edges) {
        adj[u * n + v] = 1;
        adj[v * n + u] = 1;
    }
    calc_resistance_distance(n, adj, res_pos);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++)
            cout << res_pos[i * n + j] << ' ';
        cout << endl;
    }

    delete[] adj;
    delete[] res_pos;
}
