#include "header.h"

#include <vector>
#include <set>
#include <map>
#include <tuple>
#include <queue>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>

using namespace std;

namespace cspace {

    const int _max_num_nodes = 150;
    const int _max_tot_hs = 160;
    const int _max_atom_types = 128;
    const int _range_shift_hs = 30;
    const int _range_formal_charge = 7;
    const int _max_total_valence = 12;

    const int _node_long_dim = 9;
    const int _node_real_dim = 1;
    const int _meta_long_dim = 8;
    const int _meta_real_dim = 3;

    const int _x_long_dim = _node_long_dim + _meta_long_dim;
    const int _x_real_dim = _node_real_dim + _meta_real_dim;
    const int _e_dim = 3;

    const int _num_obk_actions = 4;
    const int _obk_shift = -2;
    const int _num_rbk_actions = 3;
    const int _rbk_shift = -1;
    const int _max_excision_group = 1;
    const int _num_exn_actions = 4;
    const int _exn_shift = -2;
    const int _max_global_neg_hs = 4;

    const int _node_embeddings = _max_atom_types + 10 + _range_shift_hs * 2 + _range_formal_charge * 2 + _max_total_valence + _max_tot_hs + 30;
    const int _edge_embeddings = 8;
    const int _action_embeddings = 50;

    const double _mass_e = 0.000548579909065;
    const double _mass_H = 1.00782503223;


    void hash_combine(size_t& seed, size_t new_hash)
    {
         seed ^= new_hash + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
    }

    size_t Node::get_hash() const
    {
        size_t seed = 19961025ULL;
        hash_combine(seed, atomic_number);
        hash_combine(seed, hs);
        hash_combine(seed, shift_hs);
        hash_combine(seed, formal_charge);
        hash_combine(seed, total_valence);
        hash_combine(seed, no_excision);
        return seed;
    }

    size_t Edge::get_hash() const
    {
        size_t seed = 1000000009ULL;
        /* is_on_ring might not be calculated at the moment calling get_hash */
        // hash_combine(seed, is_on_ring);
        hash_combine(seed, is_broken);
        return seed;
    }

    void _shrink(vector<Node>& nodes, vector<vector<pair<int, Edge>>>& edges, vector<int>& visited)
    {
        int u, m, n = nodes.size();
        for (u = m = 0; u < n; u++)
            visited[u] = visited[u] ? m++ : -1;

        m = 0;
        for (u = 0; u < n; u++)
            if (visited[u] != -1)
                nodes[m++] = nodes[u];
        nodes.resize(m);
        m = 0;
        for (u = 0; u < n; u++)
            if (visited[u] != -1) {
                vector<pair<int, Edge>> es;
                for (const auto& e : edges[u])
                    if (visited[e.first] != -1)
                        es.emplace_back(visited[e.first], e.second);
                edges[m++] = move(es);
            }
        edges.resize(m);
    }

    void Graph::calc_hash()
    {
        assert(_node_labels.empty());
        vector<vector<pair<int, size_t>>> edges;
        for (unsigned u = 0; u < nodes.size(); u++) {
            _node_labels.push_back(nodes[u].get_hash());
            edges.emplace_back();
            for (const auto& e: this->edges[u])
                edges[u].emplace_back(e.first, e.second.get_hash());
        }

        _hash_value = 19940614ULL;
        vector<size_t> new_labels;
        vector<size_t> label_list;
        int num_nodes = _node_labels.size();
        for (int it = 0; it < 6; it++) {
            new_labels = _node_labels;
            for (int u = 0; u < num_nodes; u++) {
                label_list.clear();
                for (const auto& e: edges[u]) {
                    size_t tmp_hash = e.second;
                    hash_combine(tmp_hash, _node_labels[e.first]);
                    label_list.push_back(tmp_hash);
                }
                sort(label_list.begin(), label_list.end());
                for (size_t tmp_hash : label_list)
                    hash_combine(new_labels[u], tmp_hash);
            }

            _node_labels = new_labels;
            sort(new_labels.begin(), new_labels.end());
            for (int u = 0, v; u < num_nodes; u = v) {
                for (v = u + 1; v < num_nodes && new_labels[u] == new_labels[v]; v++);
                hash_combine(_hash_value, new_labels[u]);
                hash_combine(_hash_value, v - u);
            }
        }
    }

    int Graph::get_tot_hs() const
    {
        int res = 0;
        for (const auto& node : nodes)
            res += node.hs + node.shift_hs;
        return res;
    }

    void Graph::break_single_bond(int node_charged, int node_neutral, int h_change)
    {
        int u, n = nodes.size();
        nodes[node_charged].shift_hs += h_change;

        vector<int> visited(n, 0);
        visited[node_charged] = 1;
        queue<int> bfs;
        for (bfs.push(node_charged); bfs.size(); bfs.pop()) {
            u = bfs.front();
            for (const auto& e : edges[u])
                if (!visited[e.first] && e.first != node_neutral && e.second.is_broken == 0) {
                    visited[e.first] = 1;
                    bfs.push(e.first);
                }
        }
        _shrink(nodes, edges, visited);
    }

    void Graph::break_ring_bond(int u, int v, int h_change)
    {
        nodes[u].shift_hs += h_change;
        nodes[v].shift_hs -= h_change;

        for (auto& e: edges[u])
            if (e.first == v) {
                assert(e.second.is_broken == 0);
                e.second.is_broken = 1;
                break;
            }
        for (auto& e: edges[v])
            if (e.first == u) {
                assert(e.second.is_broken == 0);
                e.second.is_broken = 2;
                break;
            }
    }

    void Graph::excision(map<tuple<int, int, int>, int>& elim_rand_dict, int x, int y, int h_change)
    {
        assert(x < y);
        int h_change_0 = h_change / 2;
        int h_change_1 = h_change - h_change_0;
        if (h_change_0 != h_change_1) {
            tuple<int, int, int> key = make_tuple(x, y, h_change);
            auto it = elim_rand_dict.find(key);
            int r;
            if (it == elim_rand_dict.end())
                r = elim_rand_dict[key] = rand() % 2;
            else
                r = it->second;
            if (r == 1)
                swap(h_change_0, h_change_1);
        }
        nodes[x].shift_hs += h_change_0;
        nodes[y].shift_hs += h_change_1;
        nodes[x].no_excision = nodes[y].no_excision = 1;

        int u, n = nodes.size();
        vector<int> pre(n, -2);
        pre[x] = -1;
        queue<int> bfs;
        for (bfs.push(x); bfs.size(); bfs.pop()) {
            u = bfs.front();
            for (const auto& e : edges[u])
                if (pre[e.first] == -2) {
                    pre[e.first] = u;
                    bfs.push(e.first);
                    if (e.first == y)
                        break;
                }
        }

        vector<int> path;
        for (u = y; u != -1; u = pre[u])
            path.push_back(u);
        int a = path[1], b = path[path.size() - 2];
        vector<int> visited(n, 0);
        visited[x] = visited[y] = 1;
        for (bfs.push(x), bfs.push(y); bfs.size(); bfs.pop()) {
            u = bfs.front();
            for (const auto& e : edges[u])
                if (!visited[e.first] && e.first != a && e.first != b) {
                    visited[e.first] = 1;
                    bfs.push(e.first);
                }
        }
        edges[x].emplace_back(y, Edge());
        edges[y].emplace_back(x, Edge());
        _shrink(nodes, edges, visited);
    }

    void Graph::perform_action(Graph& graph, int action)
    {
        graph.nodes = nodes;
        graph.edges = edges;

        for (const auto& [kind, u, v] : action_rec)
            if (kind == 0) {
                if (action < _num_obk_actions) {
                    graph.break_single_bond(u, v, action + _obk_shift);
                    return;
                }
                else
                    action -= _num_obk_actions;
            }
            else if (kind == 1) {
                if (action < _num_rbk_actions) {
                    graph.break_ring_bond(u, v, action + _rbk_shift);
                    return;
                }
                else
                    action -= _num_rbk_actions;
            }
            else if (kind == 2) {
                if (action < _num_exn_actions) {
                    graph.excision(this->elim_rand_dict, u, v, action + _exn_shift);
                    return;
                }
                else
                    action -= _num_exn_actions;
            }
            else
                assert(0);
        assert(0);
    }

    bool cmp(const pair<int, Edge>& e1, const pair<int, Edge>& e2)
    {
        return e1.first < e2.first;
    }

    bool Graph::operator==(const Graph& other) const
    {
        if (_hash_value != other._hash_value || nodes.size() != other.nodes.size())
            return false;
        vector<int> r_to_l(nodes.size(), -1);
        return _try_match(0, *this, other, r_to_l);
    }

    bool _try_match(int u, const Graph& lhs, const Graph& rsh, vector<int>& r_to_l)
    {
        int n = lhs.nodes.size();
        if (u == n)
            return true;
        for (int v = 0; v < n; v++)
            if (r_to_l[v] == -1 && lhs._node_labels[u] == rsh._node_labels[v] && lhs.nodes[u] == rsh.nodes[v]) {
                r_to_l[v] = u;

                /* test neighbors of u and v */
                vector<pair<int, Edge>> u_edges, v_edges;
                for (const auto& e : rsh.edges[v])
                    if (r_to_l[e.first] != -1)
                        v_edges.emplace_back(r_to_l[e.first], e.second);
                for (const auto& e: lhs.edges[u])
                    if (e.first < u)
                        u_edges.push_back(e);
                sort(u_edges.begin(), u_edges.end(), cmp);
                sort(v_edges.begin(), v_edges.end(), cmp);

                if (u_edges == v_edges && _try_match(u + 1, lhs, rsh, r_to_l))
                    return true;

                r_to_l[v] = -1;
            }
        return false;
    }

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
                    mat[i * n + j] = mat[i * n + i] + mat[j * n + j] - mat[i * n + j] * 2;
        for (int i = 0; i < n; i++)
            mat[i * n + i] = 0.0;
        copy(mat, mat + n * n, res_pos);
        delete[] mat;
    }

    void c_generate_data(
        Graph* graph, long long* meta_long, float* meta_real, string precursor_type, int max_excision_group, int is_root,
        long long* x_long, float* x_real, long long* edge_long, long long* spatial_pos, float* res_pos, long long* action_pos,
        long long* degree, long long* obk_edge, long long* obk_comp, long long* rbk_edge, long long* exn_quad, long long* exn_comp,
        long long* node_type_edge, int* ret_six_ints)
    {
        int n_node = graph->nodes.size();

        graph->tot_mass = 0.0;
        for (const auto& node : graph->nodes)
            graph->tot_mass += node.mass + (node.hs + node.shift_hs) * _mass_H;
        if (precursor_type == "[M+H]+")
            graph->tot_mass += _mass_H - _mass_e;
        else if (precursor_type == "[M-H]-")
            graph->tot_mass += _mass_e - _mass_H;
        else
            assert(false);

        vector<vector<int>> _graph(n_node);
        vector<pair<int, int>> _broken_edges;
        for (int u = 0; u < n_node; u++)
            for (const auto& e : graph->edges[u]) {
                if (e.second.is_broken == 0)
                    _graph[u].push_back(e.first);
                else if (e.second.is_broken == 1)
                    _broken_edges.emplace_back(u, e.first);
            }

        // set<pair<int, int>> bridges
        // vector<pair<pair<int, int>, bool>> bonds_to_break
        auto [bridges, bonds_to_break] = calc_cleavage(_graph, _broken_edges);
        for (int u = 0; u < n_node; u++)
            for (auto& e : graph->edges[u]) {
                assert(e.second.is_on_ring == 0);
                if (e.second.is_broken == 0)
                    e.second.is_on_ring = !bridges.count({u, e.first});
            }
        for (int u = 0; u < n_node; u++) {
            graph->nodes[u].is_on_ring = 0;
            for (const auto& e : graph->edges[u])
                if (e.second.is_on_ring) {
                    graph->nodes[u].is_on_ring = 1;
                    break;
                }
        }

        int tot_hs = graph->get_tot_hs();
        int dims[] = {_max_atom_types, 10, _range_shift_hs * 2 + 1, _range_formal_charge * 2 + 1, _max_total_valence, 2, 2, 2, _max_tot_hs, 2, 2, 2, 4, 3, 2, 3, 2};

        /* x_long */
        for (int i = 0; i < n_node; i++) {
            long long* p = x_long + i * _x_long_dim;
            p[0] = graph->nodes[i].atomic_number;
            p[1] = graph->nodes[i].hs;
            p[2] = graph->nodes[i].shift_hs + _range_shift_hs;
            p[3] = graph->nodes[i].formal_charge + _range_formal_charge;
            p[4] = graph->nodes[i].total_valence;
            p[5] = graph->nodes[i].is_on_ring;
            p[6] = graph->nodes[i].no_excision;
            p[7] = is_root;
            p[8] = tot_hs + 10;
            memcpy(p + 9, meta_long, sizeof(long long) * _meta_long_dim);
            int offset = 2;
            for (int j = 0; j < _x_long_dim; j++) {
                assert(p[j] >= 0 && p[j] < dims[j]);
                p[j] += offset;
                offset += dims[j];
            }
        }

        /* x_real */
        for (int i = 0; i < n_node; i++) {
            float* p = x_real + i * _x_real_dim;
            p[0] = graph->tot_mass / 100;
            memcpy(p + _node_real_dim, meta_real, sizeof(float) * _meta_real_dim);
        }

        /* adj */
        long long* adj = new long long[n_node * n_node];
        memset(adj, 0, sizeof(long long) * n_node * n_node);
        /* _graph is guaranteed to be undirectional */
        for (int u = 0; u < n_node; u++)
            for (int v : _graph[u])
                adj[u * n_node + v] = 1;

        /* edge_long */
        fill(edge_long, edge_long + n_node * n_node * 2, 1);
        if (n_node > 1) {
            for (int u = 0; u < n_node; u++)
                for (const auto& e : graph->edges[u]) {
                    edge_long[u * n_node * 2 + e.first * 2 + 0] = e.second.is_on_ring + 2;
                    edge_long[u * n_node * 2 + e.first * 2 + 1] = e.second.is_broken + 4;
                }
        }

        /* spatial_pos */
        queue<int> bfs;
        memset(spatial_pos, -1, sizeof(long long) * n_node * n_node);
        for (int u = 0; u < n_node; u++) {
            long long* p = spatial_pos + u * n_node;
            p[u] = 1;
            for (bfs.push(u); !bfs.empty(); bfs.pop()) {
                int v = bfs.front();
                for (int k : _graph[v])
                    if (p[k] == -1) {
                        p[k] = p[v] + 1;
                        bfs.push(k);
                    }
            }
        }

        /* res_pos */
        calc_resistance_distance(n_node, adj, res_pos);

        int pred_global_neg_hs, pred_halt, num_obk = 0, num_rbk = 0, num_exn = 0, num_actions = 0;
        vector<int> vis(n_node, -1);
        vector<int> dep(n_node, 0);
        vector<int> pre_node(n_node, 0);
        vector<int> pre_ring(n_node, 0);

        fill(action_pos, action_pos + n_node * n_node, 1);
        if (is_root) {
            pred_global_neg_hs = 1;
            pred_halt = 0;
            num_actions += _max_global_neg_hs + 2;
        }
        else {
            pred_global_neg_hs = 0;
            pred_halt = _broken_edges.empty();

            // vector<pair<pair<int, int>, bool>> bonds_to_break = calc_cleavage(_graph, _broken_edges);
            for (const auto& bb : bonds_to_break) if (bb.second) {
                auto [s, t] = bb.first;

                long long* comp = obk_comp + num_obk * 2 * n_node;
                long long* comp_c = obk_comp + num_obk * 2 * n_node + n_node;
                comp[s] = 1;
                for (bfs.push(s); !bfs.empty(); bfs.pop()) {
                    int u = bfs.front();
                    for (const auto &e : graph->edges[u])
                        if (!comp[e.first] && e.first != t && e.second.is_broken == 0) {
                            comp[e.first] = 1;
                            bfs.push(e.first);
                        }
                }
                for (int i = 0; i < n_node; i++)
                    comp_c[i] = 1 - comp[i];

                action_pos[s * n_node + t] += 1;
                action_pos[t * n_node + s] += 2;
                obk_edge[num_obk * 2] = s;
                obk_edge[num_obk * 2 + 1] = t;
                num_obk++;
                graph->action_rec.emplace_back(0, s, t);
                num_actions += _num_obk_actions;
            }

            // vector<pair<pair<int, int>, bool>> bonds_to_break = calc_cleavage(_graph, _broken_edges);
            for (const auto& bb : bonds_to_break) if (!bb.second) {
                auto [s, t] = bb.first;

                action_pos[s * n_node + t] += 4;
                action_pos[t * n_node + s] += 8;
                rbk_edge[num_rbk * 2] = s;
                rbk_edge[num_rbk * 2 + 1] = t;
                num_rbk++;
                graph->action_rec.emplace_back(1, s, t);
                num_actions += _num_rbk_actions;
            }

            if (_broken_edges.empty()) {
                int k, u, v;
                vector<int> vec;
                for (int s = 0; s < n_node; s++) {
                    pre_node[s] = -1;
                    pre_ring[s] = 0;
                    dep[s] = 0;
                    vis[s] = s;
                    for (bfs.push(s); !bfs.empty(); bfs.pop()) {
                        int t = bfs.front();
                        if (s < t && dep[t] >= 2 && !pre_ring[t]) {
                            u = v = pre_node[t];
                            for ( ; dep[u] > 1; u = pre_node[u]);

                            long long* comp0 = exn_comp + num_exn * 3 * n_node;
                            long long* comp1 = exn_comp + num_exn * 3 * n_node + n_node;
                            long long* comp2 = exn_comp + num_exn * 3 * n_node + n_node * 2;

                            vec = {u};
                            comp1[u] = 1;
                            for (int lo = 0; lo < vec.size(); lo++) {
                                k = vec[lo];
                                if (graph->nodes[k].no_excision)
                                    break;
                                for (int kk : _graph[k])
                                    if (kk != s && kk != t && !comp1[kk]) {
                                        comp1[kk] = 1;
                                        vec.push_back(kk);
                                    }
                            }
                            if (graph->nodes[k].no_excision) {
                                for (int kk : vec)
                                    comp1[kk] = 0;
                                continue;
                            }

                            vec = {s};
                            comp0[s] = 1;
                            for (int lo = 0; lo < vec.size(); lo++) {
                                k = vec[lo];
                                for (int kk : _graph[k])
                                    if (kk != u && !comp0[kk]) {
                                        comp0[kk] = 1;
                                        vec.push_back(kk);
                                    }
                            }

                            vec = {t};
                            comp2[t] = 1;
                            for (int lo = 0; lo < vec.size(); lo++) {
                                k = vec[lo];
                                for (int kk : _graph[k])
                                    if (kk != v && !comp2[kk]) {
                                        comp2[kk] = 1;
                                        vec.push_back(kk);
                                    }
                            }

                            for (int i = 0; i < n_node; i++)
                                assert(comp0[i] + comp1[i] + comp2[i] == 1);

                            exn_quad[num_exn * 4] = s;
                            exn_quad[num_exn * 4 + 1] = u;
                            exn_quad[num_exn * 4 + 2] = v;
                            exn_quad[num_exn * 4 + 3] = t;
                            num_exn++;
                            graph->action_rec.emplace_back(2, s, t);
                            num_actions += _num_exn_actions;
                        }

                        if (dep[t] > _max_excision_group)
                            continue;

                        for (const auto& e : graph->edges[t])
                            if ((s != t || !e.second.is_on_ring) && vis[e.first] != s) {
                                pre_node[e.first] = t;
                                pre_ring[e.first] = e.second.is_on_ring;
                                dep[e.first] = dep[t] + 1;
                                vis[e.first] = s;
                                bfs.push(e.first);
                            }
                    }
                }
            }
        }

        for (int i = 0; i < n_node; i++) {
            degree[i] = 1;
            for (int j = 0; j < n_node; j++)
                degree[i] += adj[i * n_node + j];
        }

        for (int i = 0; i < n_node; i++)
            for (int j = 0; j < n_node; j++) {
                node_type_edge[(i * n_node + j) * 2] = graph->nodes[i].atomic_number + 3;
                node_type_edge[(i * n_node + j) * 2 + 1] = graph->nodes[j].atomic_number + 3 + _max_atom_types;
            }

        delete[] adj;
        ret_six_ints[0] = pred_global_neg_hs;
        ret_six_ints[1] = pred_halt;
        ret_six_ints[2] = num_obk;
        ret_six_ints[3] = num_rbk;
        ret_six_ints[4] = num_exn;
        ret_six_ints[5] = num_actions;
    }
}

