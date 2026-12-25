/* Four questions for a SAT solver: two random 3-SAT formulas, one of them near the hard ratio, colours for a graph, and pigeons that do not fit into their holes. */
#include "vf.h"

#include <vector>

#include "cadical.hpp"

struct Formula {
    int variables;
    std::vector<int> literals; /* as in a DIMACS file: a zero ends each clause */
};

enum { FORMULAS = 4 };

static Formula formulas[FORMULAS];
static int answers[FORMULAS];
static std::vector<int> models[FORMULAS];

static void clause(Formula &f, const int *lits, int n) {
    f.literals.insert(f.literals.end(), lits, lits + n);
    f.literals.push_back(0);
}

static void random3(Formula &f, int n, int clauses) {
    f.variables = n;
    for (int i = 0; i < clauses; i++) {
        int c[3];
        for (int k = 0; k < 3; k++) {
            do c[k] = 1 + (int)vf_below((uint32_t)n);
            while ((k > 0 && c[k] == abs(c[0])) || (k > 1 && c[k] == abs(c[1])));
            if (vf_below(2)) c[k] = -c[k];
        }
        clause(f, c, 3);
    }
}

static void colours(Formula &f, int nodes, int edges, int k) {
    f.variables = nodes * k;
    for (int v = 0; v < nodes; v++) {
        int c[8];
        for (int i = 0; i < k; i++) c[i] = v * k + i + 1;
        clause(f, c, k);
    }
    for (int e = 0; e < edges; e++) {
        int a = (int)vf_below((uint32_t)nodes), b = (int)vf_below((uint32_t)nodes);
        if (a == b) continue;
        for (int i = 0; i < k; i++) {
            int c[2] = {-(a * k + i + 1), -(b * k + i + 1)};
            clause(f, c, 2);
        }
    }
}

static void pigeons(Formula &f, int holes) {
    f.variables = (holes + 1) * holes;
    for (int p = 0; p <= holes; p++) {
        int c[16];
        for (int h = 0; h < holes; h++) c[h] = p * holes + h + 1;
        clause(f, c, holes);
        for (int q = 0; q < p; q++)
            for (int h = 0; h < holes; h++) {
                int two[2] = {-(p * holes + h + 1), -(q * holes + h + 1)};
                clause(f, two, 2);
            }
    }
}

static void setup(const char *) {
    random3(formulas[0], 100, 426);
    random3(formulas[1], 200, 760);
    colours(formulas[2], 150, 330, 3);
    pigeons(formulas[3], 6);
}

static void prepare() {
    for (int i = 0; i < FORMULAS; i++) {
        answers[i] = 0;
        models[i].assign((size_t)formulas[i].variables, 0);
    }
}

VF_WORK void work_cadical_cnf() {
    for (int i = 0; i < FORMULAS; i++) {
        CaDiCaL::Solver s;
        s.set("quiet", 1);
        for (int lit : formulas[i].literals) s.add(lit);
        answers[i] = s.solve();
        for (int v = 0; answers[i] == 10 && v < formulas[i].variables; v++) models[i][(size_t)v] = s.val(v + 1);
    }
}

static uint64_t digest() {
    uint64_t sum = 0;
    for (int i = 0; i < FORMULAS; i++) {
        VF_CHECK(answers[i] == 10 || answers[i] == 20);
        /* A model has to make a literal true in every clause. */
        bool good = answers[i] == 20, all = true;
        for (int lit : formulas[i].literals) {
            if (lit)
                good |= models[i][(size_t)abs(lit) - 1] == lit;
            else
                all &= good, good = answers[i] == 20;
        }
        VF_CHECK(all);
        sum = vf_bytes(vf_add(sum, (uint64_t)answers[i]), models[i].data(), models[i].size() * sizeof(int));
    }
    VF_CHECK(answers[3] == 20);
    return sum;
}

VF_MAIN(cadical_cnf)
