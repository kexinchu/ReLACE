/**
 * Adaptive RL module implementation.
 */
#include "ourslib/adaptive_rl.h"
#include <fstream>
#include <cmath>
#include <algorithm>
#include <random>
#include <numeric>

namespace ours {

namespace {
const double kTiny = 1e-10;
// Discrete deltas: -1, 0, +1 per dimension; we only use actions with at most 2 non-zero.
const int kDeltas[] = {-1, 0, 1};
const int kNumDeltas = 3;
}  // namespace

AdaptiveRLModule::AdaptiveRLModule(const RLConfig& config) : config_(config) {
    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    size_t num_actions = actions.size();
    theta_.resize(4 + num_actions, 0.0);
    bias_ = 0.0;
}

void AdaptiveRLModule::BuildDiscreteActionSet(std::vector<RLAction>& out) const {
    out.clear();
    for (int dk : kDeltas) {
        for (int dt : kDeltas) {
            for (int dm : kDeltas) {
                for (int dn : kDeltas) {
                    int nnz = (dk != 0 ? 1 : 0) + (dt != 0 ? 1 : 0) + (dm != 0 ? 1 : 0) + (dn != 0 ? 1 : 0);
                    if (nnz <= 2)  // at most 2 params changed (README)
                        out.push_back(RLAction{dk, dt, dm, dn});
                }
            }
        }
    }
}

int AdaptiveRLModule::ActionToIndex(const RLAction& a) const {
    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    for (size_t i = 0; i < actions.size(); ++i) {
        if (actions[i].dk == a.dk && actions[i].dt == a.dt && actions[i].dm == a.dm && actions[i].dn == a.dn)
            return static_cast<int>(i);
    }
    return -1;
}

RLAction AdaptiveRLModule::IndexToAction(int idx) const {
    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    if (idx < 0 || (size_t)idx >= actions.size())
        return RLAction{0, 0, 0, 0};
    return actions[idx];
}

void AdaptiveRLModule::Featurize(const RLState& s, const RLAction& a, std::vector<double>& feat) const {
    feat.clear();
    feat.push_back(s.L_p95 / (config_.L_max + kTiny));
    feat.push_back(s.dL_p95 / (config_.L_max + kTiny));
    feat.push_back(s.H / (config_.H_max + kTiny));
    feat.push_back(s.dH / (config_.H_max + kTiny));
    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    int idx = ActionToIndex(a);
    for (size_t i = 0; i < actions.size(); ++i)
        feat.push_back(i == (size_t)idx ? 1.0 : 0.0);
}

double AdaptiveRLModule::Predict(const RLState& s, const RLAction& a) const {
    if (theta_.empty()) return 0.0;
    std::vector<double> f;
    Featurize(s, a, f);
    if (f.size() != theta_.size()) return 0.0;
    double y = bias_;
    for (size_t i = 0; i < f.size(); ++i) y += theta_[i] * f[i];
    return y;
}

double AdaptiveRLModule::Uncertainty(const RLState& s, const RLAction& a) const {
    (void)s;
    (void)a;
    // Simple: constant exploration bonus (could use count-based later).
    return config_.beta_ucb;
}

RLAction AdaptiveRLModule::HeuristicAction(const RLState& s, const RuntimeParams& current) const {
    RLAction a{0, 0, 0, 0};
    // Recall priority: prefer repair (k, t). Hardness high -> more repair (decrease k = more frequent, or increase t = more queries).
    // Latency high -> more cleanup (increase n or m).
    if (s.H > config_.H_max * 0.8 || s.dH > config_.epsilon_H) {
        if (current.t < config_.t_max) a.dt = 1;
        else if (current.k > config_.k_min) a.dk = -1;
    }
    if (s.L_p95 > config_.L_max * 0.8 || s.dL_p95 > config_.epsilon_L) {
        if (a.dk != 0 || a.dt != 0) { /* already 1 param; add at most one more */ }
        else if (current.n < config_.n_max) a.dn = 1;
        else if (current.m < config_.m_max) a.dm = 1;
    }
    if (s.H < config_.H_max * 0.3 && s.L_p95 < config_.L_max * 0.5) {
        if (current.t > config_.t_min) a.dt = -1;
        else if (current.n > config_.n_min) a.dn = -1;
    }
    return a;
}

RuntimeParams AdaptiveRLModule::ApplyAction(const RLAction& a, const RuntimeParams& current) const {
    auto clip = [](double v, int lo, int hi) -> int {
        if (v < lo) return lo;
        if (v > hi) return hi;
        return static_cast<int>(std::round(v));
    };
    double rho = config_.rho;
    RuntimeParams next;
    next.k = clip(current.k * std::pow(rho, a.dk), config_.k_min, config_.k_max);
    next.t = clip(current.t * std::pow(rho, a.dt), config_.t_min, config_.t_max);
    next.m = clip(current.m * std::pow(rho, a.dm), config_.m_min, config_.m_max);
    next.n = clip(current.n * std::pow(rho, a.dn), config_.n_min, config_.n_max);
    return next;
}

double AdaptiveRLModule::ConstraintCost(const RLState& s) const {
    double cL = std::max(0.0, (s.L_p95 - config_.L_max) / (config_.L_max + kTiny));
    double cDL = std::max(0.0, (s.dL_p95 - config_.epsilon_L) / (config_.L_max + kTiny));
    double cH = std::max(0.0, (s.H - config_.H_max) / (config_.H_max + kTiny));
    double cDH = std::max(0.0, (s.dH - config_.epsilon_H) / (config_.H_max + kTiny));
    return config_.w_L * cL + config_.w_dL * cDL + config_.w_H * cH + config_.w_dH * cDH;
}

double AdaptiveRLModule::ActionReg(const RLAction& a) const {
    return std::abs(a.dk) + std::abs(a.dt) + std::abs(a.dm) + std::abs(a.dn);
}

void AdaptiveRLModule::RecordWarmup(const RLState& s, const RLAction& a, double loss_next) {
    warmup_s_.push_back(s);
    warmup_a_.push_back(a);
    warmup_loss_.push_back(loss_next);
}

bool AdaptiveRLModule::FitOffline() {
    if (warmup_s_.size() < 5) return false;
    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    size_t num_actions = actions.size();
    theta_.resize(4 + num_actions, 0.0);
    bias_ = 0.0;

    // Normal equation: (X'X) theta = X'y. X = [feat rows], y = loss.
    size_t n = warmup_s_.size();
    size_t d = 4 + num_actions;
    std::vector<double> Xty(d + 1, 0.0);
    std::vector<std::vector<double>> XtX(d + 1, std::vector<double>(d + 1, 0.0));
    for (size_t i = 0; i < n; ++i) {
        std::vector<double> f;
        Featurize(warmup_s_[i], warmup_a_[i], f);
        double y = warmup_loss_[i];
        // f has size d; add bias column 1
        for (size_t j = 0; j < d; ++j) {
            Xty[j] += f[j] * y;
            for (size_t k = 0; k < d; ++k) XtX[j][k] += f[j] * f[k];
            XtX[j][d] += f[j];
        }
        Xty[d] += y;
        for (size_t k = 0; k < d; ++k) XtX[d][k] += f[k];
        XtX[d][d] += 1.0;
    }
    // Solve (XtX + 1e-4*I) theta = Xty (ridge).
    for (size_t i = 0; i <= d; ++i) XtX[i][i] += 1e-4;
    // Gauss elimination (small d)
    std::vector<double> b = Xty;
    for (size_t col = 0; col <= d; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row <= d; ++row)
            if (std::abs(XtX[row][col]) > std::abs(XtX[pivot][col])) pivot = row;
        if (pivot != col) {
            std::swap(XtX[col], XtX[pivot]);
            std::swap(b[col], b[pivot]);
        }
        if (std::abs(XtX[col][col]) < 1e-12) continue;
        double scale = 1.0 / XtX[col][col];
        for (size_t j = col; j <= d; ++j) XtX[col][j] *= scale;
        b[col] *= scale;
        for (size_t row = 0; row <= d; ++row) {
            if (row == col) continue;
            double t = XtX[row][col];
            for (size_t j = col; j <= d; ++j) XtX[row][j] -= t * XtX[col][j];
            b[row] -= t * b[col];
        }
    }
    for (size_t i = 0; i < d; ++i) theta_[i] = b[i];
    bias_ = b[d];
    trained_ = true;
    return true;
}

RLAction AdaptiveRLModule::SelectAction(const RLState& s, const RuntimeParams& current) {
    RLAction a_heur = HeuristicAction(s, current);
    if (!trained_) return a_heur;

    std::vector<RLAction> actions;
    BuildDiscreteActionSet(actions);
    // A(s): at most 2 params different from a_heur (already enforced in action set; further filter by L0 distance to a_heur).
    double best_val = 1e30;
    RLAction best_a = a_heur;
    for (const RLAction& a : actions) {
        int diff = (a.dk != a_heur.dk ? 1 : 0) + (a.dt != a_heur.dt ? 1 : 0) + (a.dm != a_heur.dm ? 1 : 0) + (a.dn != a_heur.dn ? 1 : 0);
        if (diff > 2) continue;
        double pred = Predict(s, a);
        double unc = Uncertainty(s, a);
        double ucb = pred - config_.beta_ucb * unc;  // minimize loss, so lower is better; explore with -unc
        if (ucb < best_val) { best_val = ucb; best_a = a; }
    }
    return best_a;
}

void AdaptiveRLModule::RecordOnline(const RLState& s, const RLAction& a, double loss_next) {
    online_s_.push_back(s);
    online_a_.push_back(a);
    online_loss_.push_back(loss_next);
    online_epoch_count_++;
    if (online_epoch_count_ % config_.update_interval_U == 0 && online_s_.size() >= 3) {
        // Incremental update: refit on warmup + online
        size_t old_warmup = warmup_s_.size();
        for (size_t i = 0; i < online_s_.size(); ++i) {
            warmup_s_.push_back(online_s_[i]);
            warmup_a_.push_back(online_a_[i]);
            warmup_loss_.push_back(online_loss_[i]);
        }
        FitOffline();
        // Restore warmup only (keep online for next time)
        while (warmup_s_.size() > old_warmup) {
            warmup_s_.pop_back();
            warmup_a_.pop_back();
            warmup_loss_.pop_back();
        }
    }
}

bool AdaptiveRLModule::Save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) return false;
    uint32_t n = static_cast<uint32_t>(theta_.size());
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(theta_.data()), n * sizeof(double));
    out.write(reinterpret_cast<const char*>(&bias_), sizeof(bias_));
    uint8_t t = trained_ ? 1 : 0;
    out.write(reinterpret_cast<const char*>(&t), 1);
    return out.good();
}

bool AdaptiveRLModule::Load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t n = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    if (n > 1000) return false;
    theta_.resize(n);
    in.read(reinterpret_cast<char*>(theta_.data()), n * sizeof(double));
    in.read(reinterpret_cast<char*>(&bias_), sizeof(bias_));
    uint8_t t = 0;
    in.read(reinterpret_cast<char*>(&t), 1);
    trained_ = (t != 0);
    return in.good();
}

}  // namespace ours
