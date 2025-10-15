/*****************************************************************************************[Main.cc]
Copyright (c) 2003-2006, Niklas Een, Niklas Sorensson
Copyright (c) 2007-2010, Niklas Sorensson

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
associated documentation files (the "Software"), to deal in the Software without restriction,
including without limitation the rights to use, copy, modify, merge, publish, distribute,
sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or
substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT
OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
**************************************************************************************************/

#include <iostream>
#include <vector>
#include <cassert>
#include <unordered_set>
#include <set>
#include <unordered_map>
#include <functional>

#include "Dimacs.h"
#include "Solver.h"


using namespace Minisat;
using namespace std;


/*
 * Input:
 *     graph: undirected edges to describe the whole graph
 *     broken_edges: already broken directed edges
 *  Output:
 *      all possible directed edges to break, with a second bool indicating whether a full cleavage
 *
 *  This function defines the art of programming, algorithm, and engineering
 */
pair<set<pair<int, int>>,
     vector<pair<pair<int, int>, bool>>> calc_cleavage(vector<vector<int>> graph, vector<pair<int, int>> broken_edges)
{
    /*
     * Step one: remove all broken edges and compute the remaining block-cut tree
     */
    int n = graph.size(), tt = 0;
    assert(n > 1);
    vector<int> num(n), low(n), art(n), stk;
    vector<vector<int>> comps;
    vector<pair<pair<int, int>, bool>> res;

    function<void(int, int)> dfs = [&](int u, int p)
    {
        num[u] = low[u] = ++tt;
        stk.push_back(u);

        for (int v : graph[u])
            if (v != p) {
                if (!num[v]) {
                    dfs(v, u);
                    low[u] = min(low[u], low[v]);

                    if (low[v] >= num[u]) {
                        art[u] = num[u] > 1 || num[v] > 2;
                        comps.push_back({u});
                        while (comps.back().back() != v) {
                            comps.back().push_back(stk.back());
                            stk.pop_back();
                        }
                    }
                }
                else
                    low[u] = min(low[u], num[v]);
            }
    };

    dfs(0, -1);
    assert(tt == n);

    set<pair<int, int>> bridges;
    for (const auto& comp : comps)
        if (comp.size() == 2) {
            bridges.emplace(comp[0], comp[1]);
            bridges.emplace(comp[1], comp[0]);
        }

    if (broken_edges.empty()) {
        for (int u = 0; u < n; u++)
            for (int v : graph[u])
                res.emplace_back(make_pair(u, v), bridges.count({u, v}));
        return make_pair(bridges, res);
    }

    /*
     * build the block-cut tree
     * indices [0, {number of cut nodes}) are cut nodes
     * and node from {number of cut nodes} are biconnected blocks
     */
    vector<vector<int>> tree;
    vector<int> id(n);
    vector<int> cut_to_node(n, -1);
    for (int u = 0; u < n; u++)
        if (art[u]) {
            id[u] = tree.size();
            cut_to_node[tree.size()] = u;
            tree.emplace_back();
        }
    int num_cuts = tree.size();

    for (const auto& comp : comps) {
        int node = tree.size();
        tree.emplace_back();
        for (int u : comp) {
            if (!art[u])
                id[u] = node;
            else {
                tree[node].push_back(id[u]);
                tree[id[u]].push_back(node);
            }
        }
    }

    /* find the chain of block-cut tree */
    vector<int> pre(tree.size());
    vector<int> bfs;
    unordered_map<int, vector<pair<int, int>>> mm; // from block number to all pairs of s->t
    vector<int> chain;
    /*
     * Modify the codes to allow broken_edges can happen in any order
     */
    for (auto it = broken_edges.begin(); it != broken_edges.end(); ++it) {
        auto [s, t] = *it;
        /* recover the chain from s to t */
        int ds = id[s], dt = id[t];
        fill(pre.begin(), pre.end(), -2);

        bfs.clear();
        bfs.push_back(dt);
        pre[dt] = -1;
        while (!bfs.empty()) {
            int u = bfs.back();
            bfs.pop_back();
            for (int v : tree[u])
                if (pre[v] == -2) {
                    pre[v] = u;
                    bfs.push_back(v);
                }
        }
        chain.clear();
        for (int k = ds; k != -1; k = pre[k])
            chain.push_back(k);
        /* chain from ds to dt in the block-cut tree */
        for (size_t i = 0; i < chain.size(); i++)
            if (chain[i] >= num_cuts) {
                /* do it. This is a block-node */
                int ft = i == 0 ? s : cut_to_node[chain[i - 1]];
                int sd = i + 1 == chain.size() ? t : cut_to_node[chain[i + 1]];
                mm[chain[i]].emplace_back(ft, sd);
            }
    }

    vec<Lit> lits;
    for (auto it = mm.begin(); it != mm.end(); ++it) {
        /*
         * The candidate block must be intersect of all s and t pairs
         */
        if ((*it).second.size() < broken_edges.size())
            continue;
        int block = (*it).first;

        /* first thing first, figure out all nodes in this biconnedted component */
        vector<int> bnodes;
        for (int u = 0; u < n; u++)
            if (id[u] == block)
                bnodes.push_back(u);
        for (int u : tree[block])
            bnodes.push_back(cut_to_node[u]);
        unordered_map<int, int> ms;
        int m = bnodes.size();
        for (int i = 0; i < m; i++)
            ms[bnodes[i]] = i;
        assert(m >= 2);

        /* second thing second, figure out all edges in this biconnected component */
        vector<vector<int>> bedges(m);
        for (int u : bnodes)
            for (int v : graph[u])
                if (ms.count(v))
                    bedges[ms[u]].push_back(ms[v]);

        for (int u = 0; u < m; u++)
            for (int v : bedges[u]) {
                assert(u != v);
                /* check whether u->v can be served as a cleavarage */
                Solver solver;
                for (int i = 0; i < m * (m - 1) * 2; i++)
                    solver.newVar();

                /* b[m][m - 1], r[m][m - 1]
                 * b_{i, j} -> i * (m - 1) + j
                 * r_{i, j} -> i * (m - 1) + j + m * (m - 1)
                 */

    
    
                /*
                 * ~b_{k, 0} for k != u
                 * ~r_{k, 0} for k != v
                 * b_{u, 0}
                 * r_{v, 0}
                 */
                for (int k = 0; k < m; k++) {
                    solver.addClause(mkLit(k * (m - 1), k != u));
                    solver.addClause(mkLit(k * (m - 1) + m * (m - 1), k != v));
                }
                /*
                 * for i = 0, ..., m - 3
                 * b_{k, i} => b_{k, i + 1}
                 * b_{k, i + 1} => b_{k, i} | b_{neighbor_of_k, i}
                 * same for r_{..., ...}
                 */
                for (int k = 0; k < m; k++)
                    for (int i = 0; i < m - 2; i++) {
                        solver.addClause(~mkLit(k * (m - 1) + i), mkLit(k * (m - 1) + i + 1));
                        solver.addClause(~mkLit(k * (m - 1) + i + m * (m - 1)), mkLit(k * (m - 1) + i + 1 + m * (m - 1)));

                        lits.clear();
                        lits.push(~mkLit(k * (m - 1) + i + 1));
                        lits.push(mkLit(k * (m - 1) + i));
                        for (int kk : bedges[k])
                            if (!(k == u && kk == v) && !(k == v && kk == u))
                                lits.push(mkLit(kk * (m - 1) + i));
                        solver.addClause_(lits);

                        lits.clear();
                        lits.push(~mkLit(k * (m - 1) + i + 1 + m * (m - 1)));
                        lits.push(mkLit(k * (m - 1) + i + m * (m - 1)));
                        for (int kk : bedges[k])
                            if (!(k == u && kk == v) && !(k == v && kk == u))
                                lits.push(mkLit(kk * (m - 1) + i + m * (m - 1)));
                        solver.addClause_(lits);
                    }
                /*
                 * for i = 0, ..., m - 2
                 * ~b_{u, i} | ~r_{u, i}
                 * b_{u, m - 2} | r_{u, m - 2}
                 */
                for (int u = 0; u < m; u++) {
                    for (int i = 0; i < m - 1; i++)
                        solver.addClause(~mkLit(u * (m - 1) + i), ~mkLit(u * (m - 1) + i + m * (m - 1)));
                    solver.addClause(mkLit(u * (m - 1) + m - 2), mkLit(u * (m - 1) + m - 2 + m * (m - 1)));
                }
                assert(!(*it).second.empty());
                for (auto [s, t] : (*it).second) {
                    solver.addClause(mkLit(ms[s] * (m - 1) + m - 2));
                    solver.addClause(mkLit(ms[t] * (m - 1) + m - 2 + m * (m - 1)));
                }
                if (solver.simplify() && solver.solve())
                    res.emplace_back(make_pair(bnodes[u], bnodes[v]), m == 2);
            }
    }
    return make_pair(bridges, res);
}

/*
 * dist = 0 means must be connected
 * dist = 1 means excision on 1-group
 * dist = 2 means excision on 2-group
 */
#define var(i, j, k) ((i) * dist * n + (j) * n + (k))
#define cot(i, j, k) ((i) * m * (n + 1) + (j) * (n + 1) + (k) + n * dist * n)
bool is_subformula_legit(vector<int> node_labels, vector<vector<int>> edges, vector<int> formula, int dist)
{
    dist += 1;
    int n = node_labels.size();
    int m = formula.size();
    /*
     * var[n][dist][n]
     * var[depth][d][k] means diffusion on {depth} with {d} dist and node {k}
     * cot[n][m][n + 1] cot[node][element][number]
     */
    Solver solver;
    for (int i = 0; i < n * dist * n + n * m * (n + 1); i++)
        solver.newVar();
    vec<Lit> lits;

    /* initial constraints */
    lits.clear();
    for (int i = 0; i < n; i++)
        lits.push(mkLit(var(0, 0, i)));
    solver.addClause_(lits);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            solver.addClause(~mkLit(var(0, 0, i)), ~mkLit(var(0, 0, j)));
    for (int d = 1; d < dist; d++)
        for (int i = 0; i < n; i++)
            solver.addClause(~mkLit(var(0, d, i)));
    
    /* global constraints */
    for (int dep = 0; dep < n; dep++)
        for (int i = 0; i < n; i++)
            for (int d1 = 0; d1 < dist; d1++)
                for (int d2 = d1 + 1; d2 < dist; d2++)
                    solver.addClause(~mkLit(var(dep, d1, i)), ~mkLit(var(dep, d2, i)));

    for (int dep = 0; dep < n - 1; dep++) {
        // transition from dep to dep + 1
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < dist; d++)
                solver.addClause(~mkLit(var(dep, d, i)), mkLit(var(dep + 1, d, i)));

            lits.clear();
            lits.push(~mkLit(var(dep + 1, 0, i)));
            lits.push(mkLit(var(dep, 0, i)));
            for (int j : edges[i])
                for (int d = 0; d < dist; d++)
                    lits.push(mkLit(var(dep, d, j)));
            solver.addClause_(lits);
            for (int d = 1; d < dist; d++) {
                lits.clear();
                lits.push(~mkLit(var(dep + 1, d, i)));
                lits.push(mkLit(var(dep, d, i)));
                for (int j : edges[i])
                    lits.push(mkLit(var(dep, d - 1, j)));
                solver.addClause_(lits);
            }
        }
    }

    /* global constraints */
    for (int i = 0; i < n; i++)
        for (int j = 0; j < m; j++)
            for (int b1 = 0; b1 <= n; b1++)
                for (int b2 = b1 + 1; b2 <= n; b2++)
                    solver.addClause(~mkLit(cot(i, j, b1)), ~mkLit(cot(i, j, b2)));

    /* 
     * var[n - 1][0][0] => cot[0][node_labels[0]][1]
     * ~var[n - 1][0][0] => cot[0][node_labels[0]][0]
     */
    solver.addClause(~mkLit(var(n - 1, 0, 0)), mkLit(cot(0, node_labels[0], 1)));
    solver.addClause(mkLit(var(n - 1, 0, 0)), mkLit(cot(0, node_labels[0], 0)));
    for (int i = 0; i < m; i++)
        if (i != node_labels[0]) {
            for (int b = 1; b <= n; b++)
                solver.addClause(~mkLit(cot(0, i, b)));
            solver.addClause(mkLit(cot(0, i, 0)));
        }

    for (int i = 0; i < n - 1; i++)
        for (int j = 0; j < m; j++)
            if (node_labels[i + 1] == j) {
                for (int b = 0; b < n; b++) {
                    /*
                     * var[n - 1][0][i + 1] & cot[i][j][b] => cot[i + 1][j][b + 1]
                     * ~var[n - 1][0][i + 1] & cot[i][j][b] => cot[i + 1][j][b]
                     */
                    solver.addClause(~mkLit(var(n - 1, 0, i + 1)), ~mkLit(cot(i, j, b)), mkLit(cot(i + 1, j, b + 1)));
                    solver.addClause(mkLit(var(n - 1, 0, i + 1)), ~mkLit(cot(i, j, b)), mkLit(cot(i + 1, j, b)));
                }
            }
            else {
                for (int b = 0; b <= n; b++)
                    solver.addClause(~mkLit(cot(i, j, b)), mkLit(cot(i + 1, j, b)));
            }
    for (int i = 0; i < m; i++)
        solver.addClause(mkLit(cot(n - 1, i, formula[i])));
    return solver.simplify() && solver.solve();
}

#if 0
#include <queue>
#include <set>

bool verify(vector<vector<int>> edges, vector<pair<int, int>> broken_edges)
{
    int n = edges.size();
    auto [s, t] = broken_edges[0];
    set<pair<int, int>> forbid;
    for (auto [u, v] : broken_edges) {
        forbid.emplace(u, v);
        forbid.emplace(v, u);
    }
    queue<int> que;
    vector<int> vs(n, 0), vt(n, 0);
    que.push(s);
    vs[s] = 1;
    while (que.size()) {
        int k = que.front();
        que.pop();
        for (int kk : edges[k])
            if (!forbid.count(make_pair(k, kk)) && !vs[kk]) {
                vs[kk] = 1;
                que.push(kk);
            }
    }
    que.push(t);
    vt[t] = 1;
    while (que.size()) {
        int k = que.front();
        que.pop();
        for (int kk : edges[k])
            if (!forbid.count(make_pair(k, kk)) && !vt[kk]) {
                vt[kk] = 1;
                que.push(kk);
            }
    }
    for (int i = 0; i < n; i++)
        if (!(vs[i] ^ vt[i]))
            return 0;
    return 1;
}

void check1()
//vector<pair<pair<int, int>, bool>> calc_cleavage(vector<vector<int>> graph, vector<pair<int, int>> broken_edges)
{
    int maxn = 20;
    for (int o = 0; o < 1000000; o++) {
        cout << o << endl;
        int n = rand() % (maxn - 1) + 2;

        vector<vector<int>> edges(n);
        for ( ; ; ) {
            for (int i = 0; i < n; i++)
                edges[i].clear();
            double p = (double)rand() / RAND_MAX;
            for (int i = 0; i < n; i++)
                for (int j = i + 1; j < n; j++)
                    if ((double)rand() / RAND_MAX < p) {
                        edges[i].push_back(j);
                        edges[j].push_back(i);
                    }
            queue<int> que;
            vector<int> vis(n, 0);
            que.push(0);
            vis[0] = 1;
            while (que.size()) {
                int k = que.front();
                que.pop();
                for (int kk : edges[k])
                    if (!vis[kk]) {
                        vis[kk] = 1;
                        que.push(kk);
                    }
            }
            int ok = 1;
            for (int i = 0; i < n; i++)
                if (!vis[i]) {
                    ok = 0;
                    break;
                }
            if (ok) break;
        }

        vector<pair<int, int>> broken_edges;
        for ( ; ; ) {
            auto ret = calc_cleavage(edges, broken_edges);
            assert(ret.size());
            auto [ps, is_bridge] = ret[rand() % ret.size()];
            broken_edges.push_back(ps);
            if (is_bridge) break;
        }
        /*
        cout << "=============================" << endl;
        for (int i = 0; i < n; i++)
            for (auto j : edges[i])
                if (i < j)
                    cout << i << ' ' << j << endl;
        cout << "---------------------" << endl;
        for (auto [u, v] : broken_edges)
            cout << u << ' ' << v << endl;
        */

        assert(verify(edges, broken_edges));
        if (broken_edges.size() > 1) {
            for (int i = 0; i < broken_edges.size(); i++) {
                vector<pair<int, int>> _broken_edges;
                for (int j = 0; j < broken_edges.size(); j++)
                    if (i != j)
                        _broken_edges.push_back(broken_edges[j]);
                assert(!verify(edges, _broken_edges));
            }
        }
        if ((o + 1) % 100 == 0)
            cout << o + 1 << endl;
    }
}

void check2()
{
    int maxn = 20;
    int maxm = 20;
    int maxd = 2;

    for (int o = 0; o < 1000000; o++) {
        int n = rand() % maxn + 1;
        int m = rand() % maxm + 1;
        int dist = rand() % (maxd + 1);
        vector<int> node_labels;
        for (int i = 0; i < n; i++)
            node_labels.push_back(rand() % m);
        double p = (double)rand() / RAND_MAX;
        // is_subformula_legit(vector<int> node_labels, vector<vector<int>> edges, vector<int> formula, int dist)
        vector<vector<int>> edges(n);
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                if ((double)rand() / RAND_MAX < p) {
                    edges[i].push_back(j);
                    edges[j].push_back(i);
                }
        vector<int> formula(m, 0);
        for (int i = 0; i < n; i++)
            formula[node_labels[i]]++;
        for (int i = 0; i < m; i++)
            formula[i] = rand() % (formula[i] + 1);
        
        int ret_sat = is_subformula_legit(node_labels, edges, formula, dist);

        /* try brute force */
        int ret_ground = 0;
        for (int v = 1; v < (1 << n); v++) {
            vector<int> _formula(m, 0);
            for (int i = 0; i < n; i++)
                if (v >> i & 1)
                    _formula[node_labels[i]]++;
            if (formula != _formula) continue;

            // 0 covered 1, 2, 3 dist, 100 not visited
            vector<int> vis(n, 100);
            vector<int> in_que(n, 0);
            int s;
            for (s = 0; s < n; s++)
                if (v >> s & 1)
                    break;
            vis[s] = 0;
            queue<int> que;
            que.push(s);
            in_que[s] = 1;
            while (que.size()) {
                int i = que.front();
                que.pop();
                in_que[i] = 0;
                for (int j : edges[i]) {
                    // i --> j
                    int w = (v >> j & 1) ? 0 : vis[i] + 1;
                    if (w <= dist && w < vis[j]) {
                        vis[j] = w;
                        if (!in_que[j]) {
                            que.push(j);
                            in_que[j] = 1;
                        }
                    }
                }
            }
            ret_ground = 1;
            for (int i = 0; i < n; i++)
                if ((v >> i & 1) && vis[i] != 0) {
                    ret_ground = 0;
                    break;
                }
            if (ret_ground) break;
        }

        if (ret_sat ^ ret_ground) {
            cout << "Failed" << endl;
            cout << "node_labels" << endl;
            for (auto x : node_labels)
                cout << x << ' ';
            cout << endl;
            cout << "edges" << endl;
            for (int i = 0; i < n; i++)
                for (auto j : edges[i])
                    if (i < j)
                        cout << i << ' ' << j << endl;
            cout << "formula" << endl;
            for (auto x : formula)
                cout << x << ' ';
            cout << endl;
            cout << "dist" << endl;
            cout << dist << endl;
            cout << ret_sat << ' ' << ret_ground << endl;
            return;
        }
        if ((o + 1) % 100 == 0)
            cout << "Done " << o + 1 << endl;
    }
}

#include <ctime>

int main()
{
    srand((unsigned)time(NULL));
    srand(0);
    check1();
    return 0;
}

#endif
