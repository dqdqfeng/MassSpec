#ifndef HEADER_H
#define HEADER_H

#include <vector>
#include <set>
#include <map>
#include <tuple>
#include <algorithm>

#include <Eigen/Dense>

using namespace std;

namespace cspace {

    class Tiid {
    public:
        int i, k;
        double log_leaf_p;
        int dist, one_bond, ring_bond, excision;

        Tiid() {}
        Tiid(int _i, int _k, double _log_leaf_p, int _dist, int _one_bond, int _ring_bond, int _excision) :
            i(_i), k(_k), log_leaf_p(_log_leaf_p), dist(_dist), one_bond(_one_bond), ring_bond(_ring_bond), excision(_excision) {}
    };

    class Node {
    public:
        int atomic_number, hs, shift_hs, formal_charge, total_valence, is_on_ring, no_excision;
        double mass;

        Node() : atomic_number(-1) {}
        Node(int _atomic_number, int _hs, int _formal_charge, int _total_valence, double _mass)
            : atomic_number(_atomic_number), hs(_hs), shift_hs(0), formal_charge(_formal_charge), total_valence(_total_valence), is_on_ring(0), no_excision(0), mass(_mass) {}
        ~Node() {}
        size_t get_hash() const;
        bool operator==(const Node& other) const
        {
            return atomic_number == other.atomic_number && hs == other.hs && shift_hs == other.shift_hs && formal_charge == other.formal_charge && total_valence == other.total_valence && no_excision == other.no_excision;
        }
    };

    class Edge {
    public:
        int is_on_ring, is_broken;

        Edge() : is_on_ring(0), is_broken(0) {}
        ~Edge() {}
        size_t get_hash() const;
        bool operator==(const Edge& other) const { return is_broken == other.is_broken; }
    };

    class ActionRec {
    public:
        int kind, u, v;

        ActionRec(int _kind, int _u, int _v) : kind(_kind), u(_u), v(_v) {}
    };

    void _shrink(vector<Node>& nodes, vector<vector<pair<int, Edge>>>& edges, vector<int>& visited);

    class Graph {
    public:
        double tot_mass;
        vector<Node> nodes;
        vector<vector<pair<int, Edge>>> edges;
        vector<ActionRec> action_rec;

        map<tuple<int, int, int>, int> elim_rand_dict;
        size_t _hash_value;
        vector<size_t> _node_labels;

        Graph() : tot_mass(0.0), _hash_value(0) {}
        void calc_hash();
        int get_tot_hs() const;
        void break_single_bond(int node_charged, int node_neutral, int h_change);
        void break_ring_bond(int u, int v, int h_change);
        void excision(map<tuple<int, int, int>, int>&, int x, int y, int h_change);
        void perform_action(Graph& graph, int action);
        bool operator==(const Graph& other) const;
    };

    bool _try_match(int u, const Graph& lhs, const Graph& rsh, vector<int>& r_to_l);

    class GraphHash {
    public:
        size_t operator()(const Graph& graph) const { return graph._hash_value; }
    };


    void c_generate_data(
        Graph* graph, long long* meta_long, float* meta_real, string precursor_type, int max_excision_group, int is_root,
        long long* x_long, float* x_real, long long* edge_long, long long* spatial_pos, float* res_pos, long long* action_pos,
        long long* degree, long long* obk_edge, long long* obk_comp, long long* rbk_edge, long long* exn_quad, long long* exn_comp,
        long long* node_type_edge, int* ret_ints);
}

#endif
