/**
 * Adaptive parameter adjustment module (RL / Constrained Contextual Bandit).
 * Follows design in Models/README.md: state (L_p95, ΔL, H, ΔH), delta-actions (k,t,m,n),
 * constraint costs C(t), loss l(t)=C(t)+λ_R*R(t), Phase 0 warm-up, Phase 1 offline fit, Phase 2 online bandit.
 */
#ifndef OURSLIB_ADAPTIVE_RL_H
#define OURSLIB_ADAPTIVE_RL_H

#include <vector>
#include <string>
#include <cstddef>
#include <cstdint>

namespace ours {

// Epoch = 1 minute. State over last epoch.
struct RLState {
    double L_p95;      // latency p95 (ms)
    double dL_p95;     // drift of L_p95 (vs previous epoch)
    double H;          // mean hardness
    double dH;         // drift of H
    void set(double l_p95, double dl_p95, double h, double dh) {
        L_p95 = l_p95; dL_p95 = dl_p95; H = h; dH = dh;
    }
};

// Delta-action: discrete steps for k, t, m, n. Applied as: x_new = clip(x_old * rho^delta, x_min, x_max).
struct RLAction {
    int dk, dt, dm, dn;  // delta for k, t, m, n
};

// Bounds and constants (README: rho=1.1, at most 2 params changed, recall priority: prefer {k,t} then {m,n}).
struct RLConfig {
    double rho = 1.1;
    double L_max = 100.0;       // latency bound (ms)
    double epsilon_L = 10.0;    // allowed L drift (ms)
    double H_max = 1.0;         // hardness bound
    double epsilon_H = 0.05;    // allowed H drift
    double w_L = 1.0, w_dL = 1.0, w_H = 1.0, w_dH = 1.0;
    double lambda_R = 0.01;    // action regularization
    int k_min = 1, k_max = 60;
    int t_min = 10, t_max = 500;
    int m_min = 1000, m_max = 10000;
    int n_min = 1, n_max = 32;
    int T0_epochs = 30;        // Phase 0 warm-up epochs (minutes)
    int update_interval_U = 5; // Phase 2: update predictor every U epochs
    double beta_ucb = 0.5;     // exploration for Conservative-UCB
};

// Runtime params (k,t,m,n) as integers; clipped to config bounds.
struct RuntimeParams {
    int k = 1;   // repair_interval_sec
    int t = 100; // hardness_heap_size
    int m = 3000; // epoch_duration_ms
    int n = 8;   // pending_delete_page_num
};

class AdaptiveRLModule {
public:
    explicit AdaptiveRLModule(const RLConfig& config = RLConfig{});

    // Phase 0: record (s, a_heur, loss_next_epoch). Heuristic action from heuristic_action().
    void RecordWarmup(const RLState& s, const RLAction& a, double loss_next);

    // Heuristic policy: prefer recall (k,t); if hardness high increase repair (k down or t up), if latency high increase cleanup (n up or m).
    RLAction HeuristicAction(const RLState& s, const RuntimeParams& current) const;

    // Apply delta-action to current params (clip with rho^delta).
    RuntimeParams ApplyAction(const RLAction& a, const RuntimeParams& current) const;

    // Constraint costs and loss (README formulas).
    double ConstraintCost(const RLState& s) const;
    double ActionReg(const RLAction& a) const;
    double Loss(double C, const RLAction& a) const { return C + config_.lambda_R * ActionReg(a); }

    // Phase 1: fit predictor on D_0. Returns true on success.
    bool FitOffline();

    // Phase 2: select action given state. If no model or not trained, returns heuristic.
    // Conservative-UCB: a = argmin_a f(s,a) - beta * uncertainty(s,a). Only actions in A(s) with at most 2 params changed from a_heur.
    RLAction SelectAction(const RLState& s, const RuntimeParams& current);

    // Phase 2: record (s, a, loss_next) and optionally trigger incremental update.
    void RecordOnline(const RLState& s, const RLAction& a, double loss_next);

    // Save/load model (weights for linear or small MLP).
    bool Save(const std::string& path) const;
    bool Load(const std::string& path);

    bool IsTrained() const { return trained_; }
    size_t WarmupSamples() const { return warmup_s_.size(); }

    const RLConfig& config() const { return config_; }

private:
    RLConfig config_;
    std::vector<RLState> warmup_s_;
    std::vector<RLAction> warmup_a_;
    std::vector<double> warmup_loss_;
    std::vector<RLState> online_s_;
    std::vector<RLAction> online_a_;
    std::vector<double> online_loss_;
    bool trained_ = false;
    int online_epoch_count_ = 0;

    // Predictor: f(s,a) -> predicted loss. Simple linear in [s; one-hot of discrete action].
    // Discrete actions: we use a small set of delta-actions (e.g. -1,0,+1 per dimension, at most 2 non-zero).
    std::vector<double> theta_;  // linear weights
    double bias_ = 0.0;

    void BuildDiscreteActionSet(std::vector<RLAction>& out) const;
    int ActionToIndex(const RLAction& a) const;
    RLAction IndexToAction(int idx) const;
    void Featurize(const RLState& s, const RLAction& a, std::vector<double>& feat) const;
    double Predict(const RLState& s, const RLAction& a) const;
    double Uncertainty(const RLState& s, const RLAction& a) const;  // simple: constant or by count
};

}  // namespace ours

#endif
