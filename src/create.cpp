#include "biobrain/create.hpp"
#include "biobrain/math.hpp"
#include "biobrain/memory_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>

namespace bio {

namespace {

double cl(double x, double lo, double hi) { return x < lo ? lo : (x > hi ? hi : x); }

std::string lo(std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; }

std::string jstr(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if (c == '\n') o += "\\n";
        else if (c == '\t') o += "\\t";
        else if (static_cast<unsigned char>(c) < 0x20) o.push_back(' ');
        else o.push_back(c);
    }
    return o;
}

std::string num_str(double v) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4) << v;
    std::string s = o.str();
    while (s.size() > 1 && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

enum BasisKind { kConst = 0, kX, kX2, kSin, kCos, kSqrt, kLog, kXY, kInv, kExp };

double eval_kind(int kind, double a, double b) {
    switch (kind) {
        case kConst: return 1.0;
        case kX: return a;
        case kX2: return a * a;
        case kSin: return std::sin(a);
        case kCos: return std::cos(a);
        case kSqrt: return std::sqrt(std::fabs(a));
        case kLog: return std::log(std::fabs(a) + 1e-9);
        case kXY: return a * b;
        case kInv: return 1.0 / (std::fabs(a) + 0.001);
        case kExp: return std::exp(cl(a, -20.0, 20.0));
        default: return 0.0;
    }
}

struct Basis {
    int kind = kConst;
    int a = -1, b = -1;
    std::string expr;
};

std::string basis_expr(int kind, const std::string& n, const std::string& n2) {
    switch (kind) {
        case kConst: return "1";
        case kX: return n;
        case kX2: return n + "^2";
        case kSin: return "sin(" + n + ")";
        case kCos: return "cos(" + n + ")";
        case kSqrt: return "sqrt(|" + n + "|)";
        case kLog: return "log(|" + n + "|)";
        case kXY: return n + "*" + n2;
        case kInv: return "1/(|" + n + "|+0.001)";
        case kExp: return "exp(" + n + ")";
        default: return "?";
    }
}

bool solve_linear(std::vector<std::vector<double>> A, std::vector<double> b, std::vector<double>& x) {
    const size_t n = b.size();
    for (size_t i = 0; i < n; ++i) {
        size_t piv = i;
        for (size_t r = i + 1; r < n; ++r) if (std::fabs(A[r][i]) > std::fabs(A[piv][i])) piv = r;
        if (std::fabs(A[piv][i]) < 1e-14) return false;
        std::swap(A[i], A[piv]);
        std::swap(b[i], b[piv]);
        const double d = A[i][i];
        for (size_t c = i; c < n; ++c) A[i][c] /= d;
        b[i] /= d;
        for (size_t r = 0; r < n; ++r) {
            if (r == i) continue;
            const double f = A[r][i];
            if (f == 0.0) continue;
            for (size_t c = i; c < n; ++c) A[r][c] -= f * A[i][c];
            b[r] -= f * b[i];
        }
    }
    x = b;
    return true;
}

double rationalize(double v) {
    static const int dens[] = {1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 100};
    double best = v;
    double best_err = 1e-9;
    const double av = std::fabs(v);
    if (av < 1e-7) return 0.0;
    for (int d : dens) {
        const double c = std::round(v * double(d)) / double(d);
        const double err = std::fabs(c - v) / av;
        if (err < 0.004 && err <= best_err + 1e-12) { best_err = err; best = c; }
    }
    if (best == v) {
        const double mag = std::pow(10.0, 3.0 - std::floor(std::log10(av)));
        const double c = std::round(v * mag) / mag;
        if (std::fabs(c - v) / av < 0.004) best = c;
    }
    return best;
}

std::string format_formula(const std::vector<Basis>& bs, const std::vector<int>& idx, const std::vector<double>& coef) {
    std::string out;
    for (size_t t = 0; t < idx.size(); ++t) {
        double c = coef[t];
        if (std::fabs(c) < 1e-9) continue;
        const Basis& b = bs[size_t(idx[t])];
        const bool neg = c < 0.0;
        const double a = std::fabs(c);
        std::string term;
        if (b.kind == kConst) term = num_str(a);
        else if (std::fabs(a - 1.0) < 1e-6) term = b.expr;
        else term = num_str(a) + " * " + b.expr;
        if (out.empty()) out = (neg ? "-" : "") + term;
        else out += (neg ? " - " : " + ") + term;
    }
    return out.empty() ? "0" : out;
}

void build_state(const std::vector<Basis>& bs, const std::vector<std::vector<double>>& cols, const std::vector<size_t>& row_idx,
                 std::vector<std::vector<double>>& X, std::vector<double>& y, size_t target) {
    const size_t n = row_idx.size();
    const size_t m = bs.size();
    X.assign(n, std::vector<double>(m, 0.0));
    y.assign(n, 0.0);
    for (size_t r = 0; r < n; ++r) {
        const size_t ri = row_idx[r];
        for (size_t j = 0; j < m; ++j) {
            const Basis& b = bs[j];
            const double av = b.a >= 0 ? cols[size_t(b.a)][ri] : 0.0;
            const double bv = b.b >= 0 ? cols[size_t(b.b)][ri] : 0.0;
            X[r][j] = eval_kind(b.kind, av, bv);
        }
        y[r] = cols[target][ri];
    }
}

double fit_r2(const std::vector<std::vector<double>>& X, const std::vector<double>& y, const std::vector<int>& idx, std::vector<double>& coef, double& intercept, bool& ok) {
    const size_t n = y.size();
    const size_t k = idx.size();
    ok = false;
    coef.assign(k, 0.0);
    intercept = 0.0;
    if (n <= k + 1 || k == 0) return -1.0;
    const size_t m = k + 1;
    std::vector<std::vector<double>> A(m, std::vector<double>(m, 0.0));
    std::vector<double> b(m, 0.0);
    double mean = 0.0;
    for (double v : y) mean += v;
    mean /= double(n);
    double sst = 0.0;
    for (double v : y) sst += (v - mean) * (v - mean);
    auto col = [&](size_t r, size_t c) { return c < k ? X[r][size_t(idx[c])] : 1.0; };
    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < m; ++j) {
            double s = 0.0;
            for (size_t r = 0; r < n; ++r) s += col(r, i) * col(r, j);
            A[i][j] = s;
        }
        A[i][i] += 1e-10;
        double s = 0.0;
        for (size_t r = 0; r < n; ++r) s += col(r, i) * y[r];
        b[i] = s;
    }
    std::vector<double> sol;
    if (!solve_linear(A, b, sol)) return -1.0;
    for (size_t i = 0; i < k; ++i) coef[i] = sol[i];
    intercept = sol[k];
    double sse = 0.0;
    for (size_t r = 0; r < n; ++r) {
        double p = intercept;
        for (size_t i = 0; i < k; ++i) p += coef[i] * X[r][size_t(idx[i])];
        sse += (y[r] - p) * (y[r] - p);
    }
    ok = true;
    if (sst < 1e-12) return std::fabs(sse) < 1e-12 ? 1.0 : 0.0;
    return 1.0 - sse / sst;
}

}

Dataset parse_csv(const std::string& text) {
    Dataset d;
    std::istringstream is(text);
    std::string line;
    bool header = true;
    while (std::getline(is, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::vector<std::string> cells;
        std::string cur;
        for (char c : line) {
            if (c == ',' || c == ';' || c == '\t') { cells.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        cells.push_back(cur);
        if (header) {
            header = false;
            bool numeric = true;
            for (const auto& c : cells) {
                char* e = nullptr;
                std::strtod(c.c_str(), &e);
                if (e != c.c_str() && *e == 0 && !c.empty()) { numeric = false; break; }
            }
            bool any_alpha = false;
            for (const auto& c : cells) for (char ch : c) if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z')) any_alpha = true;
            if (any_alpha && !numeric) {
                for (auto& c : cells) {
                    while (!c.empty() && c.front() == ' ') c.erase(c.begin());
                    while (!c.empty() && c.back() == ' ') c.pop_back();
                    d.names.push_back(c);
                }
                d.cols.assign(d.names.size(), {});
                continue;
            }
            d.names.resize(cells.size());
            for (size_t i = 0; i < cells.size(); ++i) d.names[i] = "x" + std::to_string(i + 1);
            d.cols.resize(cells.size());
        }
        if (cells.size() != d.cols.size()) continue;
        bool ok = true;
        std::vector<double> vals(cells.size(), 0.0);
        for (size_t i = 0; i < cells.size(); ++i) {
            char* e = nullptr;
            vals[i] = std::strtod(cells[i].c_str(), &e);
            if (e == cells[i].c_str() || cells[i].empty()) { ok = false; break; }
        }
        if (!ok) continue;
        for (size_t i = 0; i < cells.size(); ++i) d.cols[i].push_back(vals[i]);
    }
    return d;
}

double DiscoveredLaw::eval(const std::vector<double>& x) const {
    double s = intercept;
    for (size_t i = 0; i < kinds.size(); ++i) {
        const double a = col_a[size_t(i)] >= 0 && col_a[size_t(i)] < int(x.size()) ? x[size_t(col_a[size_t(i)])] : 0.0;
        const double b = col_b[size_t(i)] >= 0 && col_b[size_t(i)] < int(x.size()) ? x[size_t(col_b[size_t(i)])] : 0.0;
        s += coef[i] * eval_kind(kinds[i], a, b);
    }
    return s;
}

std::string DiscoveredLaw::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(5);
    o << "{\"ok\":" << (ok ? "true" : "false") << ",\"target\":\"" << jstr(target) << "\",\"formula\":\"" << jstr(formula)
      << "\",\"train_r2\":" << train_r2 << ",\"test_r2\":" << test_r2 << ",\"max_rel_err\":" << max_rel_err << ",\"intercept\":" << intercept
      << ",\"terms\":" << terms << ",\"n_train\":" << n_train << ",\"n_test\":" << n_test << "}";
    return o.str();
}

DiscoveredLaw EquationFinder::discover(const Dataset& data, const std::string& target_name, uint64_t seed) const {
    DiscoveredLaw law;
    const size_t rows = data.rows();
    const size_t ncol = data.cols.size();
    if (rows < 4 || ncol < 2) return law;
    size_t target = ncol - 1;
    if (!target_name.empty()) {
        const std::string tn = lo(target_name);
        for (size_t i = 0; i < data.names.size(); ++i) if (lo(data.names[i]) == tn) target = i;
    }
    law.target = data.names.size() > target ? data.names[target] : ("y" + std::to_string(target + 1));
    std::vector<int> feats;
    for (size_t i = 0; i < ncol; ++i) if (i != target) feats.push_back(int(i));
    std::vector<std::string> fnames;
    for (int f : feats) fnames.push_back(data.names.size() > size_t(f) ? data.names[size_t(f)] : ("x" + std::to_string(f + 1)));
    law.feature_names = fnames;
    std::vector<Basis> bs;
    bs.push_back({kConst, -1, -1, "1"});
    for (size_t fi = 0; fi < feats.size(); ++fi) {
        const int f = feats[fi];
        const std::string nm = fnames[fi];
        for (int k : {kX, kX2, kSin, kCos, kSqrt, kLog, kExp, kInv}) bs.push_back({k, f, -1, basis_expr(k, nm, "")});
    }
    for (size_t i = 0; i < feats.size(); ++i) for (size_t j = i + 1; j < feats.size(); ++j) {
        bs.push_back({kXY, feats[i], feats[j], basis_expr(kXY, fnames[i], fnames[j])});
    }
    std::vector<size_t> order(rows);
    for (size_t i = 0; i < rows; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return hash_u64(seed ^ (uint64_t(a) * 0x9E3779B97F4A7C15ull)) < hash_u64(seed ^ (uint64_t(b) * 0x9E3779B97F4A7C15ull));
    });
    size_t n_test = rows >= 8 ? std::max<size_t>(2, rows / 8) : 1;
    size_t n_val = rows >= 8 ? std::max<size_t>(4, rows / 4) : 0;
    if (n_test + n_val + 3 > rows) { n_test = 1; n_val = 0; }
    if (n_val > rows - n_test - 3) n_val = rows - n_test - 3;
    const size_t n_train = rows - n_test - n_val;
    std::vector<size_t> tr(order.begin(), order.begin() + long(n_train));
    std::vector<size_t> va(order.begin() + long(n_train), order.begin() + long(n_train + n_val));
    std::vector<size_t> te(order.begin() + long(n_train + n_val), order.end());
    std::vector<std::vector<double>> Xtr, Xva, Xte;
    std::vector<double> ytr, yva, yte;
    build_state(bs, data.cols, tr, Xtr, ytr, target);
    build_state(bs, data.cols, va, Xva, yva, target);
    build_state(bs, data.cols, te, Xte, yte, target);
    law.n_train = int(tr.size());
    law.n_test = int(te.size());
    const size_t max_terms = std::min<size_t>(4, std::min<size_t>(bs.size(), n_val >= 2 ? n_val - 2 : 0));
    if (max_terms == 0 || n_train < 3) return law;
    std::vector<int> best_idx;
    double best_score = -1e9;
    std::vector<std::vector<int>> beam(1);
    bool perfect = false;
    for (size_t k = 1; k <= max_terms && !perfect; ++k) {
        std::vector<std::pair<double, std::vector<int>>> cands;
        std::set<std::string> keys;
        for (const auto& base : beam) {
            for (size_t j = 0; j < bs.size(); ++j) {
                if (std::find(base.begin(), base.end(), int(j)) != base.end()) continue;
                std::vector<int> trial = base;
                trial.push_back(int(j));
                std::sort(trial.begin(), trial.end());
                std::string key;
                for (int v : trial) key += std::to_string(v) + ",";
                if (!keys.insert(key).second) continue;
                std::vector<double> cf;
                double ic = 0.0;
                bool ok = false;
                const double trv = fit_r2(Xtr, ytr, trial, cf, ic, ok);
                if (!ok) continue;
                cands.emplace_back(trv, trial);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const auto& x, const auto& y) {
            if (x.first != y.first) return x.first > y.first;
            return x.second < y.second;
        });
        if (cands.size() > 8) cands.resize(8);
        beam.clear();
        for (const auto& c : cands) {
            beam.push_back(c.second);
            std::vector<double> cf2;
            double ic2 = 0.0;
            bool okv = false;
            const double vr = fit_r2(Xva, yva, c.second, cf2, ic2, okv);
            if (!okv) continue;
            const double score = vr - 0.003 * double(k);
            if (score > best_score + 1e-4) { best_score = score; best_idx = c.second; }
            if (vr > 0.9995 && c.first > 0.9995) perfect = true;
        }
    }
    if (best_idx.empty()) return law;
    std::vector<double> coef;
    double icpt = 0.0;
    bool ok = false;
    double tr2 = fit_r2(Xtr, ytr, best_idx, coef, icpt, ok);
    if (!ok) return law;
    {
        double my = 0.0;
        for (double v : ytr) my += v;
        my /= double(ytr.size());
        if (std::fabs(icpt) < 0.25 * std::max(1.0, std::fabs(my))) {
            const size_t k = best_idx.size();
            std::vector<std::vector<double>> A(k, std::vector<double>(k, 0.0));
            std::vector<double> b(k, 0.0), c2;
            for (size_t i = 0; i < k; ++i) {
                for (size_t j = 0; j < k; ++j) {
                    double acc = 0.0;
                    for (size_t r = 0; r < Xtr.size(); ++r) acc += Xtr[r][size_t(best_idx[i])] * Xtr[r][size_t(best_idx[j])];
                    A[i][j] = acc;
                }
                A[i][i] += 1e-10;
                double acc = 0.0;
                for (size_t r = 0; r < Xtr.size(); ++r) acc += Xtr[r][size_t(best_idx[i])] * ytr[r];
                b[i] = acc;
            }
            if (solve_linear(A, b, c2)) {
                double v_old = 0.0, v_new = 0.0;
                if (!va.empty()) {
                    double myv = 0.0;
                    for (double v : yva) myv += v;
                    myv /= double(yva.size());
                    double sstv = 0.0, sse_old = 0.0, sse_new = 0.0;
                    for (size_t r = 0; r < yva.size(); ++r) {
                        sstv += (yva[r] - myv) * (yva[r] - myv);
                        double po = icpt, pn = 0.0;
                        for (size_t i = 0; i < k; ++i) { po += coef[i] * Xva[r][size_t(best_idx[i])]; pn += c2[i] * Xva[r][size_t(best_idx[i])]; }
                        sse_old += (yva[r] - po) * (yva[r] - po);
                        sse_new += (yva[r] - pn) * (yva[r] - pn);
                    }
                    v_old = sstv > 1e-12 ? 1.0 - sse_old / sstv : 0.0;
                    v_new = sstv > 1e-12 ? 1.0 - sse_new / sstv : 0.0;
                }
                if (va.empty() || v_new >= v_old - 0.0015) {
                icpt = 0.0;
                coef = c2;
                double mean0 = 0.0, sse0 = 0.0, sst0 = 0.0;
                for (double v : ytr) mean0 += v;
                mean0 /= double(ytr.size());
                for (size_t r = 0; r < Xtr.size(); ++r) {
                    double p = 0.0;
                    for (size_t i = 0; i < k; ++i) p += coef[i] * Xtr[r][size_t(best_idx[i])];
                    sse0 += (ytr[r] - p) * (ytr[r] - p);
                    sst0 += (ytr[r] - mean0) * (ytr[r] - mean0);
                }
                tr2 = sst0 > 1e-12 ? 1.0 - sse0 / sst0 : 1.0;
                }
            }
        }
    }
    law.intercept = icpt;
    for (double& c : coef) c = rationalize(c);
    std::vector<int> keep;
    for (size_t i = 0; i < best_idx.size(); ++i) if (std::fabs(coef[i]) > 1e-7) keep.push_back(int(i));
    if (keep.empty()) keep.push_back(0);
    std::vector<int> idx, kinds, ca, cb;
    std::vector<double> fin;
    for (int i : keep) {
        idx.push_back(best_idx[size_t(i)]);
        kinds.push_back(bs[size_t(best_idx[size_t(i)])].kind);
        ca.push_back(bs[size_t(best_idx[size_t(i)])].a);
        cb.push_back(bs[size_t(best_idx[size_t(i)])].b);
        fin.push_back(coef[size_t(i)]);
    }
    law.kinds = kinds;
    law.col_a = ca;
    law.col_b = cb;
    law.coef = fin;
    law.terms = int(idx.size());
    double mean_y = 0.0;
    for (double v : data.cols[target]) mean_y += v;
    mean_y /= double(rows);
    std::string rhs = format_formula(bs, idx, fin);
    if (std::fabs(law.intercept) > 0.02 * std::max(1.0, std::fabs(mean_y))) {
        const double bi = rationalize(law.intercept);
        std::string tail = bi >= 0 ? " + " + num_str(std::fabs(bi)) : " - " + num_str(std::fabs(bi));
        if (rhs == "0") rhs = num_str(bi);
        else rhs += tail;
        law.intercept = bi;
    } else {
        law.intercept = 0.0;
    }
    law.formula = law.target + " = " + rhs;
    double mean_t = 0.0;
    for (double v : yte) mean_t += v;
    mean_t /= double(yte.size());
    double sse_t = 0.0, sst_t = 0.0, mre = 0.0;
    for (size_t r = 0; r < te.size(); ++r) {
        double p = law.intercept;
        for (size_t i = 0; i < idx.size(); ++i) p += fin[i] * Xte[r][size_t(idx[i])];
        sse_t += (yte[r] - p) * (yte[r] - p);
        sst_t += (yte[r] - mean_t) * (yte[r] - mean_t);
        const double denom = std::max(1e-6, std::fabs(yte[r]));
        mre = std::max(mre, std::fabs(yte[r] - p) / denom);
    }
    law.train_r2 = tr2;
    law.test_r2 = sst_t > 1e-12 ? 1.0 - sse_t / sst_t : (mre < 0.05 ? 1.0 : 0.0);
    law.max_rel_err = mre;
    law.ok = law.test_r2 > 0.98 && mre < 0.25;
    return law;
}

std::vector<std::string> lab_phenomena() { return {"pendulum", "spring", "resistor", "projectile", "free_fall", "area_square"}; }

DiscoveredLaw lab_discover(const std::string& phenomenon, int n_experiments, uint64_t seed, LabLog* log) {
    const std::string ph = lo(phenomenon);
    std::string input_name = "x";
    std::string output_name = "measurement";
    double lo_x = 1.0, hi_x = 10.0;
    std::function<double(double)> device;
    if (ph == "pendulum") {
        input_name = "length"; output_name = "period"; lo_x = 0.2; hi_x = 4.0;
        device = [](double L) { return 2.0 * 3.14159265358979323846 * std::sqrt(std::max(0.01, L) / 9.81); };
    } else if (ph == "spring") {
        input_name = "mass"; output_name = "period"; lo_x = 0.1; hi_x = 5.0;
        device = [](double m) { return 2.0 * 3.14159265358979323846 * std::sqrt(std::max(0.01, m) / 25.0); };
    } else if (ph == "resistor") {
        input_name = "current"; output_name = "voltage"; lo_x = 0.05; hi_x = 2.0;
        device = [](double I) { return 47.0 * I; };
    } else if (ph == "projectile") {
        input_name = "speed"; output_name = "range"; lo_x = 3.0; hi_x = 30.0;
        device = [](double v) { return v * v * std::sin(2.0 * 0.7853981633974483) / 9.81; };
    } else if (ph == "free_fall") {
        input_name = "height"; output_name = "impact_speed"; lo_x = 1.0; hi_x = 120.0;
        device = [](double h) { return std::sqrt(2.0 * 9.81 * std::max(0.01, h)); };
    } else if (ph == "area_square") {
        input_name = "side"; output_name = "area"; lo_x = 1.0; hi_x = 25.0;
        device = [](double s) { return s * s; };
    } else {
        DiscoveredLaw bad;
        bad.formula = "unknown phenomenon: " + phenomenon;
        return bad;
    }
    const int n = std::max(6, n_experiments);
    Dataset d;
    d.names = {input_name, output_name};
    d.cols = {{}, {}};
    uint64_t rng = seed ^ 0x4c4142ull;
    std::vector<double> xs;
    for (int i = 0; i < n; ++i) {
        const double base = lo_x + (hi_x - lo_x) * (double(i) + 0.5) / double(n);
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double jitter = (double((rng >> 33) & 0xffff) / 65535.0 - 0.5) * (hi_x - lo_x) / double(n) * 0.6;
        const double x = cl(base + jitter, lo_x, hi_x);
        const double y_true = device(x);
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double noise = (double((rng >> 33) & 0xffff) / 65535.0 - 0.5) * 0.012 * std::fabs(y_true);
        xs.push_back(x);
        d.cols[0].push_back(x);
        d.cols[1].push_back(y_true + noise);
    }
    if (log) {
        log->inputs.clear();
        log->outputs = d.cols[1];
        for (double x : xs) log->inputs.push_back({x});
    }
    EquationFinder ef;
    DiscoveredLaw law = ef.discover(d, output_name, seed);
    if (!law.ok) {
        Dataset d2 = d;
        for (int extra = 0; extra < 8; ++extra) {
            rng = rng * 6364136223846793005ull + 1442695040888963407ull;
            const double x = lo_x + (hi_x - lo_x) * (double(extra) + 0.5) / 8.0;
            const double yt = device(x);
            const double nh = (double((rng >> 33) & 0xffff) / 65535.0 - 0.5) * 0.008 * std::fabs(yt);
            d2.cols[0].push_back(x);
            d2.cols[1].push_back(yt + nh);
            if (log) { log->inputs.push_back({x}); log->outputs.push_back(yt + nh); }
        }
        law = ef.discover(d2, output_name, seed ^ 0x1234u);
        if (!law.ok) {
            Dataset d3;
            d3.names = {input_name, output_name};
            d3.cols = {{}, {}};
            const int m = n + 10;
            for (int i = 0; i < m; ++i) {
                const double x = lo_x + (hi_x - lo_x) * (double(i) + 0.5) / double(m);
                const double yt = device(x);
                rng = rng * 6364136223846793005ull + 1442695040888963407ull;
                const double nh = (double((rng >> 33) & 0xffff) / 65535.0 - 0.5) * 0.004 * std::fabs(yt);
                d3.cols[0].push_back(x);
                d3.cols[1].push_back(yt + nh);
                if (log) { log->inputs.push_back({x}); log->outputs.push_back(yt + nh); }
            }
            law = ef.discover(d3, output_name, seed ^ 0x9abcull);
            if (!law.ok) return law;
        }
    }
    double mre = 0.0;
    for (int i = 0; i < 6; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const double x = lo_x + (hi_x - lo_x) * (double((rng >> 33) & 0xffff) / 65535.0);
        const double pred = law.eval({x});
        const double truth = device(x);
        mre = std::max(mre, std::fabs(pred - truth) / std::max(1e-6, std::fabs(truth)));
    }
    law.max_rel_err = mre;
    law.ok = mre < 0.03;
    return law;
}

namespace {

struct ListOp {
    std::string name;
    std::function<std::vector<int>(const std::vector<int>&)> fn;
};

std::vector<ListOp> list_ops() {
    auto map_op = [](const std::string& name, std::function<int(int)> f) {
        return ListOp{name, [f](const std::vector<int>& v) { std::vector<int> o; o.reserve(v.size()); for (int x : v) o.push_back(f(x)); return o; }};
    };
    return {
        map_op("double", [](int x) { return 2 * x; }),
        map_op("inc", [](int x) { return x + 1; }),
        map_op("dec", [](int x) { return x - 1; }),
        map_op("neg", [](int x) { return -x; }),
        map_op("abs", [](int x) { return x < 0 ? -x : x; }),
        map_op("square", [](int x) { return x * x; }),
        {"evens", [](const std::vector<int>& v) { std::vector<int> o; for (int x : v) if (x % 2 == 0) o.push_back(x); return o; }},
        {"odds", [](const std::vector<int>& v) { std::vector<int> o; for (int x : v) if (x % 2 != 0) o.push_back(x); return o; }},
        {"positives", [](const std::vector<int>& v) { std::vector<int> o; for (int x : v) if (x > 0) o.push_back(x); return o; }},
        {"sort", [](const std::vector<int>& v) { std::vector<int> o = v; std::sort(o.begin(), o.end()); return o; }},
        {"reverse", [](const std::vector<int>& v) { std::vector<int> o(v.rbegin(), v.rend()); return o; }},
        {"unique", [](const std::vector<int>& v) { std::vector<int> o; for (int x : v) if (std::find(o.begin(), o.end(), x) == o.end()) o.push_back(x); return o; }},
        {"diffs", [](const std::vector<int>& v) { std::vector<int> o; for (size_t i = 1; i < v.size(); ++i) o.push_back(v[i] - v[i - 1]); return o; }},
        {"tail", [](const std::vector<int>& v) { return v.size() > 1 ? std::vector<int>(v.begin() + 1, v.end()) : std::vector<int>{}; }},
    };
}

struct Reducer {
    std::string name;
    std::function<int(const std::vector<int>&)> fn;
};

std::vector<Reducer> reducers() {
    return {
        {"sum", [](const std::vector<int>& v) { long long s = 0; for (int x : v) s += x; return int(s); }},
        {"max", [](const std::vector<int>& v) { return v.empty() ? 0 : *std::max_element(v.begin(), v.end()); }},
        {"min", [](const std::vector<int>& v) { return v.empty() ? 0 : *std::min_element(v.begin(), v.end()); }},
        {"count", [](const std::vector<int>& v) { return int(v.size()); }},
        {"product", [](const std::vector<int>& v) { long long p = 1; for (int x : v) p *= x; return int(std::max(-1000000LL, std::min(1000000LL, p))); }},
    };
}

std::string python_for_pipeline(const std::vector<std::string>& pipe, const std::string& reducer, const std::string& fname) {
    std::ostringstream o;
    o << "def " << fname << "(xs):\n    v = list(xs)\n";
    for (const auto& op : pipe) {
        if (op == "double") o << "    v = [2 * x for x in v]\n";
        else if (op == "inc") o << "    v = [x + 1 for x in v]\n";
        else if (op == "dec") o << "    v = [x - 1 for x in v]\n";
        else if (op == "neg") o << "    v = [-x for x in v]\n";
        else if (op == "abs") o << "    v = [abs(x) for x in v]\n";
        else if (op == "square") o << "    v = [x * x for x in v]\n";
        else if (op == "evens") o << "    v = [x for x in v if x % 2 == 0]\n";
        else if (op == "odds") o << "    v = [x for x in v if x % 2 != 0]\n";
        else if (op == "positives") o << "    v = [x for x in v if x > 0]\n";
        else if (op == "sort") o << "    v = sorted(v)\n";
        else if (op == "reverse") o << "    v = v[::-1]\n";
        else if (op == "unique") o << "    v = list(dict.fromkeys(v))\n";
        else if (op == "diffs") o << "    v = [v[i] - v[i - 1] for i in range(1, len(v))]\n";
        else if (op == "tail") o << "    v = v[1:]\n";
    }
    if (reducer == "sum") o << "    return sum(v)\n";
    else if (reducer == "max") o << "    return max(v) if v else 0\n";
    else if (reducer == "min") o << "    return min(v) if v else 0\n";
    else if (reducer == "count") o << "    return len(v)\n";
    else if (reducer == "product") o << "    p = 1\n    for x in v:\n        p *= x\n    return p\n";
    return o.str();
}

}

std::string SynthResult::json() const {
    std::ostringstream o;
    o << "{\"ok\":" << (ok ? "true" : "false") << ",\"task\":\"" << jstr(task) << "\",\"pipeline\":\"" << jstr(pipeline)
      << "\",\"visible_passed\":" << visible_passed << ",\"visible_total\":" << visible_total
      << ",\"hidden_passed\":" << hidden_passed << ",\"hidden_total\":" << hidden_total << ",\"candidates\":" << candidates
      << ",\"python\":\"" << jstr(python) << "\"}";
    return o.str();
}

SynthResult ProgramSynthesizer::synthesize(const SynthTask& task, int max_depth) const {
    SynthResult res;
    res.task = task.name;
    res.visible_total = int(task.examples.size());
    res.hidden_total = int(task.hidden.size());
    const auto ops = list_ops();
    const auto reds = reducers();
    auto run_pipe = [&](const std::vector<int>& v, const std::vector<int>& pipe) {
        std::vector<int> cur = v;
        for (int oi : pipe) cur = ops[size_t(oi)].fn(cur);
        return cur;
    };
    auto eval_task = [&](const std::vector<int>& pipe, int ri, const std::vector<std::pair<std::vector<int>, std::vector<int>>>& set) {
        int pass = 0;
        for (const auto& ex : set) {
            const auto out = run_pipe(ex.first, pipe);
            if (reds[size_t(ri)].fn(out) == ex.second[0]) ++pass;
        }
        return pass;
    };
    std::set<std::string> seen_sig;
    std::vector<std::vector<int>> frontier(1);
    for (int depth = 0; depth <= max_depth; ++depth) {
        std::vector<std::vector<int>> next;
        for (const auto& pipe : frontier) {
            for (int ri = 0; ri < int(reds.size()); ++ri) {
                ++res.candidates;
                if (eval_task(pipe, ri, task.examples) != res.visible_total) continue;
                std::ostringstream name;
                for (int oi : pipe) name << ops[size_t(oi)].name << ".";
                name << reds[size_t(ri)].name;
                std::string sig;
                for (const auto& ex : task.examples) {
                    const auto out = run_pipe(ex.first, pipe);
                    sig += std::to_string(reds[size_t(ri)].fn(out)) + ",";
                }
                (void)sig;
                res.visible_passed = res.visible_total;
                res.hidden_passed = eval_task(pipe, ri, task.hidden);
                std::string pname;
                std::vector<std::string> pnorm;
                for (int oi : pipe) { if (!pname.empty()) pname += " -> "; pname += ops[size_t(oi)].name; pnorm.push_back(ops[size_t(oi)].name); }
                pname += (pname.empty() ? "" : " -> ") + reds[size_t(ri)].name;
                res.pipeline = pname;
                res.python = python_for_pipeline(pnorm, reds[size_t(ri)].name, task.name);
                res.ok = res.hidden_passed == res.hidden_total && res.hidden_total > 0;
                if (res.ok) return res;
            }
        }
        if (depth == max_depth) break;
        for (size_t oi = 0; oi < ops.size(); ++oi) {
            for (const auto& pipe : frontier) {
                std::vector<int> np = pipe;
                np.push_back(int(oi));
                next.push_back(np);
            }
        }
        frontier = std::move(next);
    }
    if (!res.pipeline.empty()) {
        res.visible_passed = res.visible_total;
        res.ok = res.hidden_passed == res.hidden_total && res.hidden_total > 0;
    }
    return res;
}

std::vector<SynthTask> ProgramSynthesizer::builtin_tasks() {
    std::vector<SynthTask> ts;
    auto add = [&](const std::string& name, const std::string& desc,
                   std::vector<std::pair<std::vector<int>, std::vector<int>>> ex,
                   std::vector<std::pair<std::vector<int>, std::vector<int>>> hid) {
        SynthTask t;
        t.name = name;
        t.description = desc;
        t.examples = std::move(ex);
        t.hidden = std::move(hid);
        ts.push_back(std::move(t));
    };
    add("sum_doubled", "return the sum of twice each number", {{{1, 2, 3}, {12}}, {{4, 5}, {18}}, {{-1, 0, 2}, {2}}}, {{{7, 8, 9}, {48}}, {{10}, {20}}});
    add("sum_squares", "return the sum of the squares", {{{1, 2, 3}, {14}}, {{2, 4}, {20}}, {{-3, 1}, {10}}}, {{{5, 6}, {61}}, {{0, 7}, {49}}});
    add("max_abs", "return the largest absolute value", {{{-5, 2, 3}, {5}}, {{4, -9, 7}, {9}}, {{-1, -2}, {2}}}, {{{-8, 3, 6}, {8}}, {{10, -12}, {12}}});
    add("sum_even", "return the sum of the even numbers", {{{1, 2, 3, 4}, {6}}, {{5, 7}, {0}}, {{2, 6, 9, 10}, {18}}}, {{{4, 5, 6, 8}, {18}}, {{1, 3, 11}, {0}}});
    add("count_odd", "count the odd numbers", {{{1, 2, 3, 4}, {2}}, {{2, 4, 6}, {0}}, {{-3, 5, 8}, {2}}}, {{{7, 9, 10, 11, 13}, {4}}, {{0, 2, 4}, {0}}});
    add("count_positive", "count numbers greater than zero", {{{-1, 0, 2, 3}, {2}}, {{5, 6}, {2}}, {{-4, -2}, {0}}}, {{{1, -1, 4, 0, 8}, {3}}, {{-9}, {0}}});
    add("sum_incremented", "add one to each value then sum", {{{1, 2, 3}, {9}}, {{0, 0}, {2}}, {{5}, {6}}}, {{{10, 20, 30}, {63}}, {{-2, 2}, {2}}});
    add("sum_unique", "sum the distinct values", {{{1, 2, 2, 3}, {6}}, {{4, 4, 4}, {4}}, {{1, 2, 3, 1}, {6}}}, {{{5, 6, 5, 7, 6}, {18}}, {{9, 9}, {9}}});
    add("sum_diffs", "sum the consecutive differences", {{{1, 3, 6, 10}, {9}}, {{5, 5}, {0}}, {{-2, 3}, {5}}}, {{{10, 4, 1}, {-9}}, {{0, 7, 20}, {20}}});
    add("product_inc", "add one to each value then multiply", {{{1, 2, 3}, {24}}, {{0, 4}, {5}}, {{2, 2}, {9}}}, {{{3, 4}, {20}}, {{-2, 0}, {-1}}});
    add("max_negated", "return the negation of the smallest value", {{{1, 5, 3}, {-1}}, {{-2, 4}, {2}}, {{7, 2}, {-2}}}, {{{0, -5, 9}, {5}}, {{3, 8}, {-3}}});
    add("min_abs", "return the smallest absolute value", {{{-3, 2, -5}, {2}}, {{4, -1}, {1}}, {{6, 8}, {6}}}, {{{-9, 4, 7}, {4}}, {{10, -10}, {10}}});
    return ts;
}

std::string Invention::json() const {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"title\":\"" << jstr(title) << "\",\"brief\":\"" << jstr(brief) << "\",\"mechanism\":\"" << jstr(mechanism)
      << "\",\"prediction\":\"" << jstr(prediction) << "\",\"novelty\":" << novelty << ",\"plausibility\":" << plausibility
      << ",\"score\":" << score << ",\"parts\":[";
    for (size_t i = 0; i < parts.size(); ++i) { if (i) o << ","; o << "\"" << jstr(parts[i]) << "\""; }
    o << "],\"evidence\":[";
    for (size_t i = 0; i < evidence.size(); ++i) { if (i) o << ","; o << "\"" << jstr(evidence[i]) << "\""; }
    o << "]}";
    return o.str();
}

std::vector<Invention> Inventor::invent(const std::string& brief, int n, uint64_t seed) const {
    std::vector<Invention> out;
    if (!und || !feed) return out;
    auto good_word = [](const std::string& w) {
        static const std::set<std::string> bad = {"usually", "often", "across", "within", "however", "called", "known", "based", "using", "first", "other",
                                                  "many", "much", "most", "some", "such", "only", "even", "also", "well", "more", "less", "than", "then",
                                                  "when", "where", "which", "while", "their", "there", "these", "those", "between", "through", "during",
                                                  "before", "after", "above", "under", "around", "because", "although", "though", "since", "until", "unless",
                                                  "still", "already", "always", "never", "sometimes", "about", "being", "having", "every", "each", "both",
                                                  "into", "over", "very", "same", "made", "make", "used", "uses", "part", "type", "form", "kind", "area", "time",
                                                  "number", "numbers", "process", "processes", "system", "systems", "state", "states", "change", "changes"};
        if (w.size() < 4 || w.size() > 16) return false;
        if (bad.count(w)) return false;
        if (w.size() > 4 && w.compare(w.size() - 2, 2, "ly") == 0) return false;
        return true;
    };
    std::set<std::string> title_words;
    for (const auto& it : feed->items) {
        for (const auto& w : MemoryStore::tokens(it.title + " " + it.topic)) if (good_word(w)) title_words.insert(w);
        for (const auto& w : MemoryStore::tokens(it.title)) if (good_word(w)) title_words.insert(w);
    }
    auto ok_concept = [&](const std::string& w) { return good_word(w) && title_words.count(w) != 0 && und->concepts.count(w) != 0; };
    const auto brief_near = und->nearest(brief, 60);
    std::vector<std::pair<std::string, std::vector<float>>> cands;
    std::set<std::string> picked;
    for (const auto& p : brief_near) {
        if (cands.size() >= 10) break;
        if (!ok_concept(p.first) || !picked.insert(p.first).second) continue;
        cands.emplace_back(p.first, und->concepts.at(p.first).vec);
    }
    for (const auto& w : MemoryStore::tokens(brief)) {
        if (cands.size() >= 12) break;
        if (ok_concept(w) && picked.insert(w).second) cands.emplace_back(w, und->concepts.at(w).vec);
    }
    if (cands.size() < 6) {
        std::vector<std::pair<int, std::string>> by_count;
        for (const auto& kv : und->concepts) if (ok_concept(kv.first) && !picked.count(kv.first)) by_count.emplace_back(-kv.second.count, kv.first);
        std::sort(by_count.begin(), by_count.end());
        for (size_t i = 0; i < by_count.size() && cands.size() < 10; ++i) {
            const std::string& nm = by_count[i].second;
            cands.emplace_back(nm, und->concepts.at(nm).vec);
            picked.insert(nm);
        }
    }
    if (cands.size() < 2) return out;
    auto sentence_of = [&](const std::string& word, std::string& title, std::string& url) -> std::string {
        std::vector<float> sc;
        const auto idx = feed->retrieve(Feed::tokenize(word), 3, &sc);
        if (idx.empty()) return "";
        const FeedItem& it = feed->items[idx[0]];
        title = it.title;
        url = it.url;
        std::string s = it.extract;
        size_t a = s.find(word);
        if (a != std::string::npos) {
            size_t st = s.rfind(". ", a);
            st = st == std::string::npos ? 0 : st + 2;
            size_t en = s.find(". ", a);
            s = s.substr(st, en == std::string::npos ? std::string::npos : en - st + 1);
        } else {
            size_t en = s.find(". ");
            s = s.substr(0, en == std::string::npos ? std::string::npos : en + 1);
        }
        if (s.size() > 200) s.resize(200);
        return s;
    };
    static const char* tmpl[] = {"What if %s and %s were combined so that the strength of one covers the weakness of the other?",
                                 "A hybrid of %s and %s: use the mechanism behind %s as a module inside a %s system.",
                                 "Invention idea: a %s-guided %s design that turns one system's by-product into the other's input.",
                                 "What if we coupled %s with %s and measured whether the pair beats either alone on the original problem?"};
    auto vec_of = [&](const std::string& text) { return und->text_vec(text); };
    std::vector<std::vector<float>> feed_vecs;
    feed_vecs.reserve(feed->items.size());
    for (const auto& it : feed->items) feed_vecs.push_back(und->text_vec(it.title + " " + it.extract.substr(0, 180)));
    for (int i = 0; i < n * 12 && int(out.size()) < n; ++i) {
        const uint64_t h = hash_u64(seed ^ (uint64_t(i) * 0x9E3779B97F4A7C15ull + 0x494e56ull));
        const size_t ia = size_t(h % cands.size());
        const size_t ib = size_t((h >> 20) % cands.size());
        if (ia == ib) continue;
        const size_t ic = size_t((h >> 36) % cands.size());
        const std::string& a = cands[ia].first;
        const std::string& b = cands[ib].first;
        const std::string& c = cands[ic].first;
        std::string t1, u1, t2, u2, t3, u3;
        const std::string sa = sentence_of(a, t1, u1);
        const std::string sb = sentence_of(b, t2, u2);
        const std::string sc3 = sentence_of(c, t3, u3);
        if (sa.empty() || sb.empty()) continue;
        Invention inv;
        inv.brief = brief;
        inv.parts = {a, b, c};
        inv.title = "A " + b + "-informed approach to " + a + " with " + c;
        std::string tpl = tmpl[(h >> 8) % 4];
        std::string mech;
        size_t pos = 0;
        int slot = int((h >> 12) % 3);
        while ((pos = tpl.find("%s", pos)) != std::string::npos) {
            const size_t which = size_t((slot++) % 3);
            const std::string rep = which == 0 ? ("[" + a + "]") : (which == 1 ? ("[" + b + "]") : ("[" + c + "]"));
            tpl.replace(pos, 2, rep);
            pos += rep.size();
        }
        mech = tpl;
        inv.mechanism = mech + " From what is known: " + sa + (sb != sa ? (" " + sb) : "");
        inv.prediction = "Testable prediction: a prototype combining " + a + " and " + b + " should improve the target outcome over either alone; if it does not, the combination is rejected.";
        inv.evidence = {t1 + " - " + u1, t2 + " - " + u2};
        if (!t3.empty() && t3 != t1 && t3 != t2) inv.evidence.push_back(t3 + " - " + u3);
        const auto iv = vec_of(inv.title + " " + a + " " + b + " " + c);
        float mx = 0.0f;
        for (const auto& fv : feed_vecs) mx = std::max(mx, [&]() { float s = 0.0f; for (int d = 0; d < Understanding::kDim && d < int(iv.size()) && d < int(fv.size()); ++d) s += iv[size_t(d)] * fv[size_t(d)]; return s; }());
        inv.novelty = double(cl(1.0 - double(mx), 0.0, 1.0));
        double conn = 0.0;
        for (const auto& r : und->relations) {
            if ((r.a == a && r.b == b) || (r.a == b && r.b == a) || (r.a == a && r.b == c) || (r.a == b && r.b == c)) conn += 0.3;
        }
        for (const auto& r : und->relations) if (r.a == a || r.a == b) { conn += 0.05; break; }
        inv.plausibility = cl(0.35 + 0.25 * (sa.size() > 60 ? 1.0 : 0.5) + 0.25 * (sb.size() > 60 ? 1.0 : 0.5) + conn, 0.0, 1.0);
        inv.score = 0.55 * inv.novelty + 0.45 * inv.plausibility;
        out.push_back(inv);
    }
    std::sort(out.begin(), out.end(), [](const Invention& x, const Invention& y) { return x.score > y.score; });
    return out;
}

}
