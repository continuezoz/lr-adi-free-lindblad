function run_all_benchmarks(selected)
%RUN_ALL_BENCHMARKS Full MATLAB R2026b benchmark suite for LR-ADI-FREE.
%   Usage:
%     run_all_benchmarks              % runs unit checks + exp1..exp5
%     run_all_benchmarks({'exp5'})    % runs selected experiments only

if nargin < 1 || isempty(selected)
    selected = {'all'};
end
run_all = any(strcmp(selected, 'all'));

scripts_dir = fileparts(mfilename('fullpath'));
root = fileparts(scripts_dir);
addpath(root);
setup_paths();
res_dir = fullfile(root, 'results');
if ~exist(res_dir, 'dir')
    mkdir(res_dir);
end

t_start = tic;

% --- Unit sanity check: expmv_action vs dense expm ---
fprintf('=== UNIT CHECK: expmv_action vs dense expm ===\n');
rng(0, 'twister');
[~, Ac_chk, ~, ~, Z0c_chk] = build_thermal_cavity(64);
v_ref = expm(0.4 * full(Ac_chk)) * Z0c_chk;
v_act = expmv_action(0.4, Ac_chk, Z0c_chk);
err_cav = norm(v_ref - v_act) / norm(v_ref);
[~, Ai_chk, ~, ~, Z0i_chk] = build_ising_chain(4, 4, 1.5, 0.5, 1.0, 5.0, 'all_to_all', 'dephasing');
v_ref2 = expm(0.4 * full(Ai_chk)) * Z0i_chk;
v_act2 = expmv_action(0.4, Ai_chk, Z0i_chk);
err_is = norm(v_ref2 - v_act2) / norm(v_ref2);
fprintf('  cavity (m=64, tau=0.4) rel err = %.2e\n', err_cav);
fprintf('  ising  (m=256, gamma=5, tau=0.4) rel err = %.2e\n', err_is);
if max(err_cav, err_is) > 1e-12
    error('run_all_benchmarks:ExpmvCheckFailed', 'expmv_action error exceeded 1e-12.');
end

% --- Metadata ---
meta = struct();
meta.matlab_version = version;
meta.os = computer;
meta.num_threads = maxNumCompThreads;
meta.timestamp = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
meta.timing_protocol = '1 warmup + median of 5 (3 for >2s runs)';
meta.expmv_cavity_rel_err = err_cav;
meta.expmv_ising_rel_err = err_is;
save_json(fullfile(res_dir, 'metadata.json'), meta);

if run_all || any(strcmp(selected, 'exp1'))
    run_exp1(res_dir);
end
if run_all || any(strcmp(selected, 'exp2a'))
    run_exp2a_cavity(res_dir);
end
if run_all || any(strcmp(selected, 'exp2b'))
    run_exp2b_1d_chain(res_dir);
end
if run_all || any(strcmp(selected, 'exp3'))
    run_exp3_jc(res_dir);
end
if run_all || any(strcmp(selected, 'exp4'))
    run_exp4_ising(res_dir);
end
if run_all || any(strcmp(selected, 'exp5'))
    run_exp5_fast_reset_jc(res_dir);
end

fprintf('\nALL SELECTED MATLAB BENCHMARKS FINISHED in %.1fs\n', toc(t_start));
end

function save_json(path, data)
fid = fopen(path, 'w', 'n', 'UTF-8');
if fid < 0
    error('save_json:IOError', 'Cannot open %s for writing.', path);
end
fprintf(fid, '%s', jsonencode(data, 'PrettyPrint', true));
fclose(fid);
fprintf('  -> saved %s\n', path);
end

function res = run_timed_solver(fn, n_reps)
% Warm up once (unrecorded), then run n_reps times and return median online time.
if nargin < 2 || isempty(n_reps)
    n_reps = 5;
end
fn(); %#ok<VUNUS>
times = zeros(n_reps, 1);
for ri = 1:n_reps
    r = fn();
    times(ri) = r.time_online;
end
res = r;
res.time_online = median(times);
end

function [shifts, lus, t_off, fillin, avg_nnz] = timed_offline(A, num_shifts, use_eig, n_reps)
if nargin < 4 || isempty(n_reps)
    n_reps = 5;
end
compute_adi_shifts_and_lus(A, num_shifts, use_eig);
t_offs = zeros(n_reps, 1);
for ri = 1:n_reps
    [shifts, lus, t_offs(ri), fillin, avg_nnz] = compute_adi_shifts_and_lus(A, num_shifts, use_eig);
end
t_off = median(t_offs);
end

function out = check_identities_on_model(label, A, Ls, gammas, Z0, tau, eta_adi, theta_W, eps_cmp)
[shifts, lus, ~, ~, ~] = compute_adi_shifts_and_lus(A, 12, true);
rn = size(Z0, 2);
V = expmv_action(tau, A, Z0);
F = [V, Z0];
J_diag = [-ones(rn, 1); ones(rn, 1)];
[~, R0] = qr(F, 0);
beta0 = sum(svd((R0 .* J_diag.') * R0'));
[Bk, X_list, alpha_list, k_it, conv, ~, rel_res] = adi_ldlh_continue( ...
    F, J_diag, shifts, lus, eta_adi, beta0, {}, [], 0, 60, 'trace');

Y = [X_list{:}];
rbar = size(Y, 2);
xi_diag = zeros(rbar, 1);
for jj = 1:numel(alpha_list)
    xi_diag((jj - 1) * 2 * rn + (1:2 * rn)) = alpha_list(jj) * J_diag;
end
W_adi = (Y .* xi_diag.') * Y';
Q0 = Z0 * Z0' - V * V';
Ad = full(A);
R_adi = Ad * W_adi + W_adi * Ad' + Q0;
R_fac = (Bk .* J_diag.') * Bk';
alg1_res_err = norm(R_adi - R_fac, 'fro');

% Theorem 4.5 (eps_W = 0)
phi1_raw = V * V';
for k = 1:numel(Ls)
    Ld = full(Ls{k});
    phi1_raw = phi1_raw + gammas(k) * (Ld * W_adi * Ld');
end
thm45_raw_err = abs(trace(phi1_raw) - 1.0 + trace(R_adi));

% Pre-compress with eps_W > 0
c12 = estimate_c12(Ls, gammas);
eps_W = theta_W * eps_cmp / max(c12, 1e-15);
[Yt, xit, theta_disc] = precompress_hermitian(Y, xi_diag, eps_W);
W_tilde = (Yt .* xit.') * Yt';
dW = W_adi - W_tilde;
dw_norm_err = abs(schatten1_norm(dW) - theta_disc);

phi1_pre = V * V';
for k = 1:numel(Ls)
    Ld = full(Ls{k});
    phi1_pre = phi1_pre + gammas(k) * (Ld * W_tilde * Ld');
end
tr_dW_term = trace((Ad + Ad') * dW);
thm45_pre_err = abs(trace(phi1_pre) - 1.0 + trace(R_adi) - tr_dW_term);

% Theorem 4.6(b)-(c)
K = numel(Ls);
blocks = cell(1, 1 + K); blocks{1} = V;
xi_parts = cell(1, 1 + K); xi_parts{1} = ones(rn, 1);
for k = 1:K
    blocks{k + 1} = Ls{k} * Yt;
    xi_parts{k + 1} = gammas(k) * xit;
end
G = [blocks{:}];
xi_hat = vertcat(xi_parts{:});
[Qg, Rg] = qr(G, 0);
Sg = (Rg .* xi_hat.') * Rg';
Sg = 0.5 * (Sg + Sg');
[U, D] = eig(Sg);
evals = real(diag(D));
[evals, order] = sort(evals, 'descend');
U = U(:, order);
q_plus = sum(evals > 0.0);
E_minus = sum(abs(evals(evals < 0.0)));
pos_ev = evals(1:q_plus);
tail = zeros(q_plus + 1, 1);
for i = q_plus:-1:1
    tail(i) = tail(i + 1) + pos_ev(i);
end
r1 = q_plus;
for cand = 1:q_plus
    if E_minus + tail(cand + 1) <= eps_cmp
        r1 = cand;
        break;
    end
end
Z_hat = Qg * (U(:, 1:r1) .* sqrt(pos_ev(1:r1)).');
rho_hat = Z_hat * Z_hat';
thm46b_err = abs(schatten1_norm(phi1_pre - rho_hat) - (E_minus + tail(r1 + 1)));
sn = sum(pos_ev(1:r1));
thm46c_err = abs(sn - (1.0 - real(trace(R_adi)) + real(tr_dW_term) + E_minus - tail(r1 + 1)));

out = struct('model', label, 'm', size(A, 1), 'k_adi', k_it, 'conv', conv, ...
    'rel_adi_res', rel_res, 'rbar_raw', rbar, 'r_W', size(Yt, 2), 'eps_W', eps_W, ...
    'theta_disc', theta_disc, 'alg1_res_identity_err', alg1_res_err, ...
    'thm45_raw_err', thm45_raw_err, 'thm45_pre_err', thm45_pre_err, ...
    'dw_norm_err', dw_norm_err, 'thm46b_err', thm46b_err, ...
    'thm46c_err', thm46c_err, 'E_minus', E_minus, 'T_r1', tail(r1 + 1), 'r1', r1);
end

function run_exp1(res_dir)
fprintf('\n=== EXPERIMENT 1: Identities, Pre-Compression Ablation & Adaptive Refinement ===\n');
liouv_err = verify_liouvillian_convention();
fprintf('  Liouvillian Kronecker assembly err: %.2e\n', liouv_err);

[~, Ac, Lsc, gsc, Z0c] = build_thermal_cavity(64, 0.2, 0.2, 5.0, 1.0, 2.0);
id_cav = check_identities_on_model('thermal_cavity_m64', Ac, Lsc, gsc, Z0c, 0.1, 1e-4, 0.1, 1e-4);
fprintf('  Cavity m=64: k=%d, rbar=%d->rW=%d, Alg1=%.2e, Thm4.5_0=%.2e, Thm4.5_pre=%.2e, Thm4.6b=%.2e, Thm4.6c=%.2e\n', ...
    id_cav.k_adi, id_cav.rbar_raw, id_cav.r_W, id_cav.alg1_res_identity_err, ...
    id_cav.thm45_raw_err, id_cav.thm45_pre_err, id_cav.thm46b_err, id_cav.thm46c_err);

[~, Ai, Lsi, gsi, Z0i] = build_ising_chain(4, 4, 1.5, 0.5, 1.0, 0.2, 'all_to_all', 'dephasing');
id_ising = check_identities_on_model('ising_d4_K4_m256', Ai, Lsi, gsi, Z0i, 0.1, 1e-4, 0.1, 1e-4);
fprintf('  Ising m=256: k=%d, rbar=%d->rW=%d, Alg1=%.2e, Thm4.5_0=%.2e, Thm4.5_pre=%.2e, Thm4.6b=%.2e, Thm4.6c=%.2e\n', ...
    id_ising.k_adi, id_ising.rbar_raw, id_ising.r_W, id_ising.alg1_res_identity_err, ...
    id_ising.thm45_raw_err, id_ising.thm45_pre_err, id_ising.thm46b_err, id_ising.thm46c_err);

% Pre-compression ablation: Ising (m=256)
[shifts_i, lus_i, ~, ~, ~] = compute_adi_shifts_and_lus(Ai, 16, true);
c12_i = estimate_c12(Lsi, gsi);
ref_i = solve_free(Ai, Lsi, gsi, Z0i, 1.0, 0.2).rho;
abl_ising = struct();
flags = [false, true];
labels = {'no_precompress', 'with_precompress'};
for idx = 1:2
    res = solve_lr_adi_free(Ai, Lsi, gsi, Z0i, 1.0, 0.2, 1e-4, 1e-3, shifts_i, lus_i, ...
        'precompress_W', flags(idx), 'theta_W', 0.1, 'c12', c12_i, 'j_max', 60);
    ef = schatten1_norm(res.Z * res.Z' - ref_i);
    abl_ising.(labels{idx}) = struct('failed', res.failed, 'max_q_raw', res.max_q_raw, ...
        'max_q_used', res.max_q_used, 'max_rW', res.max_rW, 'max_rank', res.max_rank, ...
        'mean_adi_iters', res.mean_adi_iters, 'time_online', res.time_online, ...
        'err_vs_free', ef, 'max_E_minus', res.max_E_minus);
    fprintf('  Ablation Ising %s: q_raw=%d, q_used=%d, r=%d, rW=%d, k=%.1f, Em=%.2e, err=%.2e, t=%.3fs\n', ...
        labels{idx}, res.max_q_raw, res.max_q_used, res.max_rank, res.max_rW, res.mean_adi_iters, res.max_E_minus, ef, res.time_online);
end

% Pre-compression ablation: JC (m=128)
[~, Aj, Lsj, gsj, Z0j, ~, ~] = build_jaynes_cummings(64, 1.0, 1.0, 0.6, 0.8, 0.5, 0.08, 0.35, 0.15, 3);
[shifts_j, lus_j, ~, ~, ~] = compute_adi_shifts_and_lus(Aj, 16, true);
c12_j = estimate_c12(Lsj, gsj);
ref_j = solve_free(Aj, Lsj, gsj, Z0j, 1.0, 0.1).rho;
abl_jc = struct();
for idx = 1:2
    res = solve_lr_adi_free(Aj, Lsj, gsj, Z0j, 1.0, 0.1, 1e-4, 1e-3, shifts_j, lus_j, ...
        'precompress_W', flags(idx), 'theta_W', 0.1, 'c12', c12_j, 'j_max', 40);
    ef = schatten1_norm(res.Z * res.Z' - ref_j);
    abl_jc.(labels{idx}) = struct('failed', res.failed, 'max_q_raw', res.max_q_raw, ...
        'max_q_used', res.max_q_used, 'max_rW', res.max_rW, 'max_rank', res.max_rank, ...
        'mean_adi_iters', res.mean_adi_iters, 'time_online', res.time_online, ...
        'err_vs_free', ef, 'max_E_minus', res.max_E_minus);
    fprintf('  Ablation JC %s: q_raw=%d, q_used=%d, r=%d, rW=%d, k=%.1f, Em=%.2e, err=%.2e, t=%.3fs\n', ...
        labels{idx}, res.max_q_raw, res.max_q_used, res.max_rank, res.max_rW, res.mean_adi_iters, res.max_E_minus, ef, res.time_online);
end

% Adaptive refinement: Cavity (m=64, T=0.5, tau=0.1, eps_cmp=1e-6)
[shifts_c, lus_c, ~, ~, ~] = compute_adi_shifts_and_lus(Ac, 16, true);
c12_c = estimate_c12(Lsc, gsc);
ref_tc = solve_free(Ac, Lsc, gsc, Z0c, 0.5, 0.1).rho;
cfgs = {
    'static_abort',    1e-3, false, true;
    'no_abort_static', 1e-3, false, false;
    'adaptive_refine', 1e-3, true,  true;
    'fixed_tight',     1e-6, false, true};
adapt_cav = struct();
for ci = 1:size(cfgs, 1)
    nm = cfgs{ci, 1};
    res = solve_lr_adi_free(Ac, Lsc, gsc, Z0c, 0.5, 0.1, 1e-6, cfgs{ci, 2}, shifts_c, lus_c, ...
        'precompress_W', true, 'theta_W', 0.1, 'c12', c12_c, 'j_max', 60, ...
        'adaptive_refine', cfgs{ci, 3}, 'abort_on_em_exceed', cfgs{ci, 4});
    e = struct('failed', res.failed, 'time_online', res.time_online, 'max_rank', res.max_rank, ...
        'max_rW', res.max_rW, 'max_q_raw', res.max_q_raw, 'max_q_used', res.max_q_used, ...
        'mean_adi_iters', res.mean_adi_iters, 'max_E_minus', res.max_E_minus, 'n_refinements', res.n_refinements);
    if res.failed
        e.fail_step = res.fail_step;
        e.fail_E_minus = res.fail_E_minus;
    else
        e.err_vs_free = schatten1_norm(res.Z * res.Z' - ref_tc);
    end
    adapt_cav.(nm) = e;
    fprintf('  Adapt (cavity) %s: failed=%d, q=%d->%d, r=%d, rW=%d, k=%.1f, ref=%d, Em=%.2e, t=%.3fs\n', ...
        nm, e.failed, e.max_q_raw, e.max_q_used, e.max_rank, e.max_rW, e.mean_adi_iters, e.n_refinements, e.max_E_minus, e.time_online);
end

% Adaptive refinement: Ising (m=256, T=0.2, tau=0.1, eps_cmp=1e-6)
ref_ti = solve_free(Ai, Lsi, gsi, Z0i, 0.2, 0.1).rho;
adapt_is = struct();
for ci = [1, 3]
    nm = cfgs{ci, 1};
    res = solve_lr_adi_free(Ai, Lsi, gsi, Z0i, 0.2, 0.1, 1e-6, cfgs{ci, 2}, shifts_i, lus_i, ...
        'precompress_W', true, 'theta_W', 0.1, 'c12', c12_i, 'j_max', 80, ...
        'adaptive_refine', cfgs{ci, 3}, 'abort_on_em_exceed', cfgs{ci, 4});
    e = struct('failed', res.failed, 'time_online', res.time_online, 'max_rank', res.max_rank, ...
        'max_rW', res.max_rW, 'max_q_raw', res.max_q_raw, 'max_q_used', res.max_q_used, ...
        'mean_adi_iters', res.mean_adi_iters, 'max_E_minus', res.max_E_minus, 'n_refinements', res.n_refinements);
    if res.failed
        e.fail_step = res.fail_step;
        e.fail_E_minus = res.fail_E_minus;
    else
        e.err_vs_free = schatten1_norm(res.Z * res.Z' - ref_ti);
    end
    adapt_is.(nm) = e;
    fprintf('  Adapt (ising)  %s: failed=%d, q=%d->%d, r=%d, rW=%d, k=%.1f, ref=%d, Em=%.2e, t=%.3fs\n', ...
        nm, e.failed, e.max_q_raw, e.max_q_used, e.max_rank, e.max_rW, e.mean_adi_iters, e.n_refinements, e.max_E_minus, e.time_online);
end

data = struct('liouvillian_err', liouv_err, 'identities', {{id_cav, id_ising}}, ...
    'ablation_ising_m256', abl_ising, 'ablation_jc_m128', abl_jc, ...
    'adaptive_refinement_demo', adapt_cav, 'adaptive_refinement_ising', adapt_is);
save_json(fullfile(res_dir, 'exp1_identities_ablation.json'), data);
end

function run_exp2a_cavity(res_dir)
fprintf('\n=== EXPERIMENT 2a: Thermal Bosonic Cavity (m=64, T=0.8) ===\n');
m = 64; T = 0.8; eps_cmp = 1e-5;
[~, A, Ls, gammas, Z0] = build_thermal_cavity(m, 0.2, 0.2, 5.0, 1.0, 2.0);
Ad = full(A);
nA = norm(Ad, 2);
omA = 0.5 * max(real(eig(0.5 * ((Ad + Ad') + (Ad + Ad')'))));
c12 = estimate_c12(Ls, gammas);
[shifts, lus, t_off, fillin, avg_nnz] = timed_offline(A, 16, true, 5);
fprintf('  m=%d, ||A||_2=%.2f, omega=%.4f, C12=%.2f, fillin=%.2fx, t_off=%.2fms\n', m, nA, omA, c12, fillin, t_off * 1e3);

ref_gl2 = solve_lree_variant('LREE-GL2', A, Ls, gammas, Z0, T, 0.001, 1e-9);
rho_ref = ref_gl2.Z * ref_gl2.Z';
ref_chk = solve_lree_variant('LREE-GL2', A, Ls, gammas, Z0, T, 0.002, 1e-9);
ref_diff = schatten1_norm(ref_chk.Z * ref_chk.Z' - rho_ref);
fprintf('  ref self-check: %.2e\n', ref_diff);

taus = [0.4, 0.2, 0.1, 0.05, 0.025, 0.0125];
rows = cell(numel(taus), 1);
bnames = {'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2'};
bkeys  = {'LREE', 'LREE_Trap', 'LREE_Mid', 'LREE_GL2'};
for ti = 1:numel(taus)
    tau = taus(ti);
    rf = run_timed_solver(@() solve_free(A, Ls, gammas, Z0, T, tau), 5);
    ef = schatten1_norm(rf.rho - rho_ref);
    ra = run_timed_solver(@() solve_lr_adi_free(A, Ls, gammas, Z0, T, tau, eps_cmp, 1e-3, shifts, lus, ...
        'offline_time', t_off, 'c12', c12, 'j_max', 60), 5);
    ea = schatten1_norm(ra.Z * ra.Z' - rho_ref);
    ea_free = schatten1_norm(ra.Z * ra.Z' - rf.rho);
    bl = struct();
    for bi = 1:4
        bn = bnames{bi};
        rb = run_timed_solver(@() solve_lree_variant(bn, A, Ls, gammas, Z0, T, tau, eps_cmp), 5);
        bl.(bkeys{bi}) = struct('err1', schatten1_norm(rb.Z * rb.Z' - rho_ref), ...
            'max_tr_drift', rb.max_tr_drift, 'max_rank', rb.max_rank, 'time_online', rb.time_online);
    end
    rows{ti} = struct('tau', tau, 'N', round(T / tau), ...
        'FREE', struct('err1', ef, 'max_tr_drift', rf.max_tr_drift, 'time_online', rf.time_online), ...
        'LR_ADI_FREE', struct('err1', ea, 'err_vs_free', ea_free, 'max_tr_drift', ra.max_tr_drift, ...
            'max_E_minus', ra.max_E_minus, 'max_rank', ra.max_rank, 'max_rW', ra.max_rW, ...
            'mean_adi_iters', ra.mean_adi_iters, 'n_refinements', ra.n_refinements, 'time_online', ra.time_online), ...
        'baselines', bl);
    fprintf('  tau=%.4f: FREE=%.3f ADI=%.3f(diff=%.2e,dr=%.2e,k=%.1f,r=%d,rW=%d) LREE=%.3f(dr=%.2f) Trap=%.3f(dr=%.2f) Mid=%.3f(dr=%.2f) GL2=%.3f(dr=%.2e)\n', ...
        tau, ef, ea, ea_free, ra.max_tr_drift, ra.mean_adi_iters, ra.max_rank, ra.max_rW, ...
        bl.LREE.err1, bl.LREE.max_tr_drift, bl.LREE_Trap.err1, bl.LREE_Trap.max_tr_drift, ...
        bl.LREE_Mid.err1, bl.LREE_Mid.max_tr_drift, bl.LREE_GL2.err1, bl.LREE_GL2.max_tr_drift);
end

data = struct('m', m, 'T', T, 'norm_A2', nA, 'omega_A', omA, 'C12', c12, ...
    'lu_fillin', fillin, 'lu_nnz', avg_nnz, 't_offline', t_off, 'ref_self_check', ref_diff, 'rows', {rows});
save_json(fullfile(res_dir, 'exp2a_cavity.json'), data);
end

function run_exp2b_1d_chain(res_dir)
fprintf('\n=== EXPERIMENT 2b: 1D Dissipative Open Quantum Chain (m=256..8192) ===\n');
T = 0.8;
bnames = {'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2'};
bkeys  = {'LREE', 'LREE_Trap', 'LREE_Mid', 'LREE_GL2'};

% Part 1: Convergence at m=256
m0 = 256;
[~, A, Ls, gammas, Z0] = build_1d_dissipative_chain(m0, 0.5, 0.2, 8.0, 4.0, 4.0);
Ad = full(A);
nA = norm(Ad, 2);
omA = 0.5 * max(real(eig(0.5 * ((Ad + Ad') + (Ad + Ad')'))));
c12 = estimate_c12(Ls, gammas);
[shifts, lus, t_off, fillin, ~] = timed_offline(A, 8, true, 5);
fprintf('  [Conv m=256] ||A||_2=%.2f, omega=%.3f, C12=%.1f, fillin=%.2fx\n', nA, omA, c12, fillin);

ref_256 = solve_lree_variant('LREE-GL2', A, Ls, gammas, Z0, T, 0.001, 1e-8);
rho_ref = ref_256.Z * ref_256.Z';
ref_chk = solve_lree_variant('LREE-GL2', A, Ls, gammas, Z0, T, 0.002, 1e-8);
ref_diff = schatten1_norm(ref_chk.Z * ref_chk.Z' - rho_ref);
fprintf('  ref self-check (m=256, 0.001 vs 0.002): %.2e\n', ref_diff);

taus_c = [0.4, 0.2, 0.1, 0.05, 0.025];
conv_rows = cell(numel(taus_c), 1);
for ti = 1:numel(taus_c)
    tau = taus_c(ti);
    fe = [];
    if tau >= 0.1
        rf = run_timed_solver(@() solve_free(A, Ls, gammas, Z0, T, tau), 5);
        fe = struct('err1', schatten1_norm(rf.rho - rho_ref), 'max_tr_drift', rf.max_tr_drift, 'time_online', rf.time_online);
    end
    ra = run_timed_solver(@() solve_lr_adi_free(A, Ls, gammas, Z0, T, tau, 1e-4, 1e-3, shifts, lus, ...
        'offline_time', t_off, 'c12', c12, 'j_max', 40), 5);
    ea = schatten1_norm(ra.Z * ra.Z' - rho_ref);
    bl = struct();
    for bi = 1:4
        bn = bnames{bi};
        rb = run_timed_solver(@() solve_lree_variant(bn, A, Ls, gammas, Z0, T, tau, 1e-4), 5);
        bl.(bkeys{bi}) = struct('err1', schatten1_norm(rb.Z * rb.Z' - rho_ref), ...
            'max_tr_drift', rb.max_tr_drift, 'max_rank', rb.max_rank, 'time_online', rb.time_online);
    end
    conv_rows{ti} = struct('tau', tau, 'A_tau', nA * tau, 'FREE', fe, ...
        'LR_ADI_FREE', struct('err1', ea, 'max_tr_drift', ra.max_tr_drift, 'max_E_minus', ra.max_E_minus, ...
            'max_rank', ra.max_rank, 'max_rW', ra.max_rW, 'mean_adi_iters', ra.mean_adi_iters, 'time_online', ra.time_online), ...
        'baselines', bl);
    if ~isempty(fe)
        fstr = sprintf('FREE=%.3f(%.3fs)', fe.err1, fe.time_online);
    else
        fstr = 'FREE=-';
    end
    fprintf('  tau=%.3f: %s ADI=%.3f(%.4fs,k=%.2f,dr=%.1e) LREE=%.3f(dr=%.2f) Mid=%.3f(dr=%.3f) GL2=%.3f\n', ...
        tau, fstr, ea, ra.time_online, ra.mean_adi_iters, ra.max_tr_drift, ...
        bl.LREE.err1, bl.LREE.max_tr_drift, bl.LREE_Mid.err1, bl.LREE_Mid.max_tr_drift, bl.LREE_GL2.err1);
end

% Part 2: Large-scale O(m) scaling m=256..8192
ms = [256, 512, 1024, 2048, 4096, 8192];
scaling_rows = cell(numel(ms), 1);
fprintf('  [Scaling m=256..8192, tau=0.1, T=0.8]\n');
sh2k = []; lu2k = []; t_off_2k = 0; ra_2k_01 = []; rl_2k_mid_01 = [];
for mi = 1:numel(ms)
    m = ms(mi);
    [~, Am, Lsm, gsm, Z0m] = build_1d_dissipative_chain(m, 0.5, 0.2, 8.0, 4.0, 4.0);
    c12_m = estimate_c12(Lsm, gsm);
    [sh_m, lu_m, t_off_m, fillin_m, avg_nnz_m] = timed_offline(Am, 8, false, 5);
    ra_m = run_timed_solver(@() solve_lr_adi_free(Am, Lsm, gsm, Z0m, T, 0.1, 1e-4, 1e-3, sh_m, lu_m, ...
        'offline_time', t_off_m, 'c12', c12_m, 'j_max', 30), 5);
    rl_m = run_timed_solver(@() solve_lree_variant('LREE-Mid', Am, Lsm, gsm, Z0m, T, 0.1, 1e-4), 5);
    if m == 2048
        sh2k = sh_m;
        lu2k = lu_m;
        t_off_2k = t_off_m;
        ra_2k_01 = ra_m;
        rl_2k_mid_01 = rl_m;
    end
    scaling_rows{mi} = struct('m', m, 'A_nnz', nnz(Am), 'lu_nnz', avg_nnz_m, ...
        'lu_fillin', fillin_m, 'n_shifts', numel(sh_m), 't_offline', t_off_m, ...
        't_online_adi', ra_m.time_online, 'k_mean', ra_m.mean_adi_iters, ...
        'max_rank', ra_m.max_rank, 'max_rW', ra_m.max_rW, ...
        'max_tr_drift', ra_m.max_tr_drift, 't_online_lree_mid', rl_m.time_online);
    fprintf('  m=%4d: A_nnz=%5d, lu_nnz=%5d (%.2fx), t_off=%.1fms, t_on=%.3fs, k=%.2f, r=%d/%d, Mid=%.3fs\n', ...
        m, nnz(Am), avg_nnz_m, fillin_m, t_off_m * 1e3, ra_m.time_online, ra_m.mean_adi_iters, ra_m.max_rank, ra_m.max_rW, rl_m.time_online);
end

% Part 3: Accuracy vs time at m=2048 (reusing exact m=2048 offline LU and tau=0.1 median timings)
fprintf('  [Acc vs time m=2048, T=0.8]\n');
[~, A2k, Ls2k, gs2k, Z02k] = build_1d_dissipative_chain(2048, 0.5, 0.2, 8.0, 4.0, 4.0);
c12_2k = estimate_c12(Ls2k, gs2k);
ref_2k = solve_lree_variant('LREE-GL2', A2k, Ls2k, gs2k, Z02k, T, 0.001, 1e-7);
ref_2k_chk = solve_lree_variant('LREE-GL2', A2k, Ls2k, gs2k, Z02k, T, 0.002, 1e-7);
ref_diff_2k = lr_schatten1_err(ref_2k.Z, ref_2k_chk.Z);
fprintf('  ref self-check (m=2048, 0.001 vs 0.002): %.2e\n', ref_diff_2k);
avt_rows = cell(numel(taus_c), 1);
for ti = 1:numel(taus_c)
    tau = taus_c(ti);
    if abs(tau - 0.1) < 1e-12
        ra = ra_2k_01;
    else
        ra = run_timed_solver(@() solve_lr_adi_free(A2k, Ls2k, gs2k, Z02k, T, tau, 1e-4, 1e-3, sh2k, lu2k, ...
            'offline_time', t_off_2k, 'c12', c12_2k, 'j_max', 30), 5);
    end
    ea = lr_schatten1_err(ra.Z, ref_2k.Z);
    bl = struct();
    for bi = 1:4
        bn = bnames{bi};
        if abs(tau - 0.1) < 1e-12 && strcmp(bn, 'LREE-Mid')
            rb = rl_2k_mid_01;
        else
            rb = run_timed_solver(@() solve_lree_variant(bn, A2k, Ls2k, gs2k, Z02k, T, tau, 1e-4), 5);
        end
        bl.(bkeys{bi}) = struct('err1', lr_schatten1_err(rb.Z, ref_2k.Z), ...
            'max_tr_drift', rb.max_tr_drift, 'time_online', rb.time_online, 'max_rank', rb.max_rank);
    end
    avt_rows{ti} = struct('tau', tau, ...
        'LR_ADI_FREE', struct('err1', ea, 'time_online', ra.time_online, ...
            'max_tr_drift', ra.max_tr_drift, 'mean_adi_iters', ra.mean_adi_iters, 'max_rank', ra.max_rank), ...
        'baselines', bl);
    fprintf('  tau=%.3f: ADI=%.3f(%.3fs,dr=%.1e) Trap=%.3f(%.3fs) Mid=%.3f(%.3fs) GL2=%.3f(%.3fs)\n', ...
        tau, ea, ra.time_online, ra.max_tr_drift, ...
        bl.LREE_Trap.err1, bl.LREE_Trap.time_online, bl.LREE_Mid.err1, bl.LREE_Mid.time_online, bl.LREE_GL2.err1, bl.LREE_GL2.time_online);
end

data = struct('T', T, 'norm_A2_m256', nA, 'omega_A_m256', omA, 'C12', c12, ...
    'ref_diff_256', ref_diff, 'ref_diff_2048', ref_diff_2k, 'convergence_m256', {conv_rows}, 'scaling', {scaling_rows}, ...
    'acc_vs_time_m2048', {avt_rows}, 't_offline_m2048', t_off_2k);
save_json(fullfile(res_dir, 'exp2b_chain1d.json'), data);
end

function run_exp3_jc(res_dir)
fprintf('\n=== EXPERIMENT 3: Driven-Dissipative Jaynes-Cummings (m=128, T=10) ===\n');
N_c = 64; T = 10.0; tau = 0.1; eps_cmp = 1e-4;
[~, A, Ls, gammas, Z0, n_op, sz_op] = build_jaynes_cummings(N_c, 1.0, 1.0, 0.6, 0.8, 0.5, 0.08, 0.35, 0.15, 3);
Ad = full(A);
nA = norm(Ad, 2);
omA = 0.5 * max(real(eig(0.5 * ((Ad + Ad') + (Ad + Ad')'))));
c12 = estimate_c12(Ls, gammas);
[shifts, lus, t_off, fillin, avg_nnz] = timed_offline(A, 16, true, 5);
fprintf('  m=%d, ||A||_2=%.1f, omega=%.4f, C12=%.2f, fillin=%.2fx, t_off=%.1fms\n', 2 * N_c, nA, omA, c12, fillin, t_off * 1e3);

obs = struct('n', n_op, 'sz', sz_op);
ra = run_timed_solver(@() solve_lr_adi_free(A, Ls, gammas, Z0, T, tau, eps_cmp, 1e-3, shifts, lus, ...
    'offline_time', t_off, 'c12', c12, 'j_max', 40, 'obs_ops', obs, 'record_every', 2, 'record_diagnostics', true), 3);
ref = solve_lree_variant('LREE-GL2', A, Ls, gammas, Z0, T, 0.01, 1e-6, obs, 20);
final_err = lr_schatten1_err(ra.Z, ref.Z);
fprintf('  ADI: t_on=%.2fs, k=%.1f, r=%d, rW=%d, q_raw=%d, q_used=%d, ref=%d, max_Em=%.2e, max_dr=%.2e, tr_err=%.2e, final_err=%.3f\n', ...
    ra.time_online, ra.mean_adi_iters, ra.max_rank, ra.max_rW, ra.max_q_raw, ra.max_q_used, ...
    ra.n_refinements, ra.max_E_minus, ra.max_tr_drift, ra.max_tr_err_final, final_err);

% LU fill-in scaling for cavity and JC up to m=4096
ms = [128, 256, 512, 1024, 2048, 4096];
cav_fill = cell(numel(ms), 1);
jc_fill = cell(numel(ms), 1);
for mi = 1:numel(ms)
    mt = ms(mi);
    I = speye(mt);
    [~, Ac_t] = build_thermal_cavity(mt, 0.2, 0.2, 5.0, 1.0, 2.0);
    [Lc, Uc] = lu(Ac_t + (-1.0 - 1.0i) * I);
    nc = nnz(Lc) + nnz(Uc);
    cav_fill{mi} = struct('m', mt, 'A_nnz', nnz(Ac_t), 'lu_nnz', nc, 'fillin', nc / nnz(Ac_t));

    [~, Aj_t] = build_jaynes_cummings(mt / 2, 1.0, 1.0, 0.6, 0.8, 0.5, 0.08, 0.35, 0.15, 3);
    [Lj, Uj] = lu(Aj_t + (-1.0 - 1.0i) * I);
    nj = nnz(Lj) + nnz(Uj);
    jc_fill{mi} = struct('m', mt, 'A_nnz', nnz(Aj_t), 'lu_nnz', nj, 'fillin', nj / nnz(Aj_t));
    fprintf('  LU m=%4d: cavity=%.2fx(%d), JC=%.2fx(%d)\n', mt, nc / nnz(Ac_t), nc, nj / nnz(Aj_t), nj);
end

data = struct('N_c', N_c, 'm', 2 * N_c, 'T', T, 'tau', tau, 'eps_cmp', eps_cmp, ...
    'norm_A2', nA, 'omega_A', omA, 'C12', c12, 'lu_fillin', fillin, 'lu_nnz', avg_nnz, ...
    't_offline', t_off, ...
    'adi_summary', struct('time_online', ra.time_online, 'mean_adi_iters', ra.mean_adi_iters, ...
        'max_rank', ra.max_rank, 'max_rW', ra.max_rW, 'max_q_raw', ra.max_q_raw, ...
        'max_q_used', ra.max_q_used, 'n_refinements', ra.n_refinements, ...
        'max_E_minus', ra.max_E_minus, 'max_tr_drift', ra.max_tr_drift, ...
        'max_tr_err_final', ra.max_tr_err_final, 'final_err1_vs_ref', final_err), ...
    'adi_history', struct('t', ra.hist_t, 'n', ra.hist_obs.n, 'sz', ra.hist_obs.sz, ...
        'rank', ra.hist_rank, 'rW', ra.hist_rW, 'raw_p', ra.hist_raw_p, ...
        'Em', ra.hist_Em, 'tr_drift', ra.hist_tr_drift), ...
    'ref_history', struct('t', ref.hist_t, 'n', ref.hist_obs.n, 'sz', ref.hist_obs.sz), ...
    'cavity_lu_scaling', {cav_fill}, 'jc_lu_scaling', {jc_fill});
save_json(fullfile(res_dir, 'exp3_jc_longtime.json'), data);
end

function run_exp4_ising(res_dir)
fprintf('\n=== EXPERIMENT 4: K-Qudit X-X Ising Chain Regime Boundaries & Hypercube Fill-In ===\n');
bnames = {'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2'};
bkeys  = {'LREE', 'LREE_Trap', 'LREE_Mid', 'LREE_GL2'};
specs = {
    'moderate',     0.2,  1.0, [0.5, 0.2, 0.1];
    'weak',         0.01, 1.0, [0.2, 0.1];
    'stiff_strong', 5.0,  0.8, [0.4, 0.2, 0.1, 0.05]};
regimes = struct();
for si = 1:size(specs, 1)
    nm = specs{si, 1}; gamma = specs{si, 2}; T = specs{si, 3}; taus = specs{si, 4};
    [~, A, Ls, gammas, Z0] = build_ising_chain(4, 4, 1.5, 0.5, 1.0, gamma, 'all_to_all', 'dephasing');
    Ad = full(A);
    ev = eig(Ad);
    nA = norm(Ad, 2);
    max_re = max(real(ev));
    max_im = max(abs(imag(ev)));
    stiff_ratio = max_im / max(abs(max_re), 1e-15);
    c12 = estimate_c12(Ls, gammas);
    rho_ref = compute_exact_reference(A, Ls, gammas, Z0, T);
    [shifts, lus, t_off, fillin, ~] = timed_offline(A, 16, true, 5);
    fprintf('  [Regime: %s] gamma=%.2f, ||A||_2=%.2f, |Im|/|Re|=%.1f, fillin=%.2fx\n', nm, gamma, nA, stiff_ratio, fillin);

    rows = cell(numel(taus), 1);
    for ti = 1:numel(taus)
        tau = taus(ti);
        rf = run_timed_solver(@() solve_free(A, Ls, gammas, Z0, T, tau), 5);
        ef = schatten1_norm(rf.rho - rho_ref);
        ra = run_timed_solver(@() solve_lr_adi_free(A, Ls, gammas, Z0, T, tau, 1e-4, 1e-3, shifts, lus, ...
            'offline_time', t_off, 'c12', c12, 'j_max', 80), 5);
        adi = struct('failed', ra.failed, 'time_online', ra.time_online, ...
            'mean_adi_iters', ra.mean_adi_iters, 'max_rank', ra.max_rank, ...
            'max_rW', ra.max_rW, 'max_E_minus', ra.max_E_minus);
        if ra.failed
            adi.fail_step = ra.fail_step;
            adi.fail_E_minus = ra.fail_E_minus;
        else
            adi.err1 = schatten1_norm(ra.Z * ra.Z' - rho_ref);
            adi.max_tr_drift = ra.max_tr_drift;
        end
        bl = struct();
        for bi = 1:4
            bn = bnames{bi};
            rb = run_timed_solver(@() solve_lree_variant(bn, A, Ls, gammas, Z0, T, tau, 1e-4), 5);
            bl.(bkeys{bi}) = struct('err1', schatten1_norm(rb.Z * rb.Z' - rho_ref), ...
                'max_tr_drift', rb.max_tr_drift, 'time_online', rb.time_online);
        end
        rows{ti} = struct('tau', tau, 'A_tau', nA * tau, ...
            'FREE', struct('err1', ef, 'time_online', rf.time_online), ...
            'LR_ADI_FREE', adi, 'baselines', bl);
        if ra.failed
            fprintf('    tau=%.2f: FREE=%.3f(%.2fs) ADI=FAIL(st=%d,Em=%.2e,k=%.0f) LREE=%.3f Mid=%.3f GL2=%.3f\n', ...
                tau, ef, rf.time_online, ra.fail_step, ra.fail_E_minus, ra.mean_adi_iters, bl.LREE.err1, bl.LREE_Mid.err1, bl.LREE_GL2.err1);
        else
            fprintf('    tau=%.2f: FREE=%.3f(%.2fs) ADI=%.3f(%.3fs,k=%.1f,dr=%.2e,Em=%.2e) LREE=%.3f(dr=%.2f) Trap=%.3f(dr=%.2f) Mid=%.3f GL2=%.3f\n', ...
                tau, ef, rf.time_online, adi.err1, adi.time_online, adi.mean_adi_iters, adi.max_tr_drift, adi.max_E_minus, ...
                bl.LREE.err1, bl.LREE.max_tr_drift, bl.LREE_Trap.err1, bl.LREE_Trap.max_tr_drift, bl.LREE_Mid.err1, bl.LREE_GL2.err1);
        end
    end
    regimes.(nm) = struct('gamma', gamma, 'T', T, 'norm_A2', nA, 'stiff_ratio', stiff_ratio, ...
        'lu_fillin', fillin, 't_offline', t_off, 'rows', {rows});
end

% Non-Hurwitz amplitude damping (d=2, K=4, m=16, g=0)
[~, An, Lsn, gsn, Z0n] = build_ising_chain(2, 4, 1.5, 0.5, 0.0, 0.5, 'all_to_all', 'amplitude_damping');
ev_n = eig(full(An));
max_re_n = max(real(ev_n));
lyap_min = min(abs(ev_n + conj(ev_n).'), [], 'all');
rho_ref_n = compute_exact_reference(An, Lsn, gsn, Z0n, 1.0);
nh_solvers = struct();
for bi = 1:4
    bn = bnames{bi};
    rb = run_timed_solver(@() solve_lree_variant(bn, An, Lsn, gsn, Z0n, 1.0, 0.1, 1e-6), 5);
    nh_solvers.(bkeys{bi}) = struct('err1', schatten1_norm(rb.Z * rb.Z' - rho_ref_n), 'time_online', rb.time_online);
end
fprintf('  [Non-Hurwitz m=16] maxRe=%.2e, min|li+lj*|=%.2e, LREE=%.3f, Mid=%.3f, GL2=%.3f\n', ...
    max_re_n, lyap_min, nh_solvers.LREE.err1, nh_solvers.LREE_Mid.err1, nh_solvers.LREE_GL2.err1);

% Hypercube LU fill-in (K=6,8,10,12)
Ks = [6, 8, 10, 12];
ising_fill = cell(numel(Ks), 1);
for ki = 1:numel(Ks)
    K = Ks(ki); mq = 2^K;
    [~, Aq] = build_ising_chain(2, K, 1.5, 0.5, 1.0, 0.2, 'nn', 'dephasing');
    I = speye(mq);
    lu(Aq + (-1.0 - 1.0i) * I); % warmup
    n_lu_reps = 3 + 2 * (mq <= 1024);
    t_lus = zeros(n_lu_reps, 1);
    for ri = 1:n_lu_reps
        t0 = tic;
        [Lq, Uq] = lu(Aq + (-1.0 - 1.0i) * I);
        t_lus(ri) = toc(t0);
    end
    t_lu = median(t_lus);
    nq = nnz(Lq) + nnz(Uq);
    ising_fill{ki} = struct('K', K, 'm', mq, 'A_nnz', nnz(Aq), 'lu_nnz', nq, 'fillin', nq / nnz(Aq), 't_1lu', t_lu);
    fprintf('  Ising nn K=%2d (m=%4d): A_nnz=%5d, lu_nnz=%7d (%.2fx), t_1lu=%.3fs\n', K, mq, nnz(Aq), nq, nq / nnz(Aq), t_lu);
end

data = struct('regimes', regimes, ...
    'non_hurwitz', struct('m', 16, 'max_re', max_re_n, 'min_lyap_eig', lyap_min, 'solvers', nh_solvers), ...
    'ising_nn_lu_scaling', {ising_fill});
save_json(fullfile(res_dir, 'exp4_ising_regimes.json'), data);
end

function run_exp5_fast_reset_jc(res_dir)
fprintf('\n=== EXPERIMENT 5: Two-Timescale Fast-Reset Jaynes-Cummings ===\n');
kappa_q = 800.0; T = 1.0; eps_cmp = 1e-5; eta_adi = 1e-4; num_shifts = 16; j_max = 80;
bnames = {'LREE', 'LREE-Trap', 'LREE-Mid', 'LREE-GL2'};
bkeys  = {'LREE', 'LREE_Trap', 'LREE_Mid', 'LREE_GL2'};

% Part A: m=128
[~, A128, Ls128, gs128, Z0_128, ~, ~, P1_128, P2_128] = build_fast_reset_jc(64);
c12_128 = estimate_c12(Ls128, gs128);
nA_128 = norm(full(A128), 2);
[sh128, lu128, t_off_128, fill_128, nnz_128] = timed_offline(A128, num_shifts, true, 5);
ref_128 = solve_lree_variant('LREE-GL2', A128, Ls128, gs128, Z0_128, T, 5e-4, 1e-8);
ref2_128 = solve_lree_variant('LREE-GL2', A128, Ls128, gs128, Z0_128, T, 1e-3, 1e-8);
self_128 = lr_schatten1_err(ref_128.Z, ref2_128.Z);
rho_ref_128 = ref_128.Z * ref_128.Z';
p1_ref_128 = real(sum(conj(ref_128.Z) .* (P1_128 * ref_128.Z), 'all'));
p2_ref_128 = real(sum(conj(ref_128.Z) .* (P2_128 * ref_128.Z), 'all'));
fprintf('  [m=128] ||A||_2=%.1f, C12=%.1f, fill=%.2fx, t_off=%.1fms, self=%.2e, P1/P2=%.4f/%.4f\n', ...
    nA_128, c12_128, fill_128, t_off_128 * 1e3, self_128, p1_ref_128, p2_ref_128);

taus_128 = [0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625, 0.001953125];
rows_128 = cell(numel(taus_128), 1);
for ti = 1:numel(taus_128)
    tau = taus_128(ti);
    fe = [];
    if tau >= 0.0625
        rf = run_timed_solver(@() solve_free(A128, Ls128, gs128, Z0_128, T, tau), 5);
        fe = struct('err1', schatten1_norm(rf.rho - rho_ref_128), 'time_online', rf.time_online, ...
            'max_tr_drift', rf.max_tr_drift, ...
            'P1', real(trace(P1_128 * rf.rho)), 'P2', real(trace(P2_128 * rf.rho)));
    end
    ae = [];
    if tau >= 0.015625
        ra = run_timed_solver(@() solve_lr_adi_free(A128, Ls128, gs128, Z0_128, T, tau, eps_cmp, eta_adi, sh128, lu128, ...
            'offline_time', t_off_128, 'c12', c12_128, 'j_max', j_max), 5);
        ae = struct('failed', ra.failed, 'err1', lr_schatten1_err(ra.Z, ref_128.Z), ...
            'time_online', ra.time_online, 'mean_adi_iters', ra.mean_adi_iters, ...
            'max_rank', ra.max_rank, 'max_rW', ra.max_rW, 'max_E_minus', ra.max_E_minus, ...
            'max_tr_drift', ra.max_tr_drift, 'n_refinements', ra.n_refinements, ...
            'P1', real(sum(conj(ra.Z) .* (P1_128 * ra.Z), 'all')), ...
            'P2', real(sum(conj(ra.Z) .* (P2_128 * ra.Z), 'all')));
    end
    bl = struct();
    for bi = 1:4
        bn = bnames{bi};
        rb = run_timed_solver(@() solve_lree_variant(bn, A128, Ls128, gs128, Z0_128, T, tau, eps_cmp), 5);
        bl.(bkeys{bi}) = struct('err1', lr_schatten1_err(rb.Z, ref_128.Z), ...
            'time_online', rb.time_online, 'max_tr_drift', rb.max_tr_drift, 'max_rank', rb.max_rank, ...
            'P1', real(sum(conj(rb.Z) .* (P1_128 * rb.Z), 'all')), ...
            'P2', real(sum(conj(rb.Z) .* (P2_128 * rb.Z), 'all')));
    end
    rows_128{ti} = struct('tau', tau, 'FREE', fe, 'LR_ADI_FREE', ae, 'baselines', bl);
    if ~isempty(ae) && ~isempty(fe)
        fprintf('    tau=%.5f: FREE=%.4f(%.3fs,dr=%.1e) ADI=%.4f(%.3fs,k=%.1f,r=%d/%d,dr=%.1e) LREE=%.4f Trap=%.4f Mid=%.4f GL2=%.4f\n', ...
            tau, fe.err1, fe.time_online, fe.max_tr_drift, ae.err1, ae.time_online, ae.mean_adi_iters, ae.max_rank, ae.max_rW, ae.max_tr_drift, ...
            bl.LREE.err1, bl.LREE_Trap.err1, bl.LREE_Mid.err1, bl.LREE_GL2.err1);
    elseif ~isempty(ae)
        fprintf('    tau=%.5f: ADI=%.4f(%.3fs,k=%.1f) LREE=%.4f Trap=%.4f Mid=%.4f GL2=%.4f\n', ...
            tau, ae.err1, ae.time_online, ae.mean_adi_iters, bl.LREE.err1, bl.LREE_Trap.err1, bl.LREE_Mid.err1, bl.LREE_GL2.err1);
    else
        fprintf('    tau=%.5f: LREE=%.4f Trap=%.4f Mid=%.4f GL2=%.4f\n', ...
            tau, bl.LREE.err1, bl.LREE_Trap.err1, bl.LREE_Mid.err1, bl.LREE_GL2.err1);
    end
end

% Part B: m=2048
[~, A2k, Ls2k, gs2k, Z0_2k, ~, ~, P1_2k, P2_2k] = build_fast_reset_jc(1024);
c12_2k = estimate_c12(Ls2k, gs2k);
[sh2k, lu2k, t_off_2k, fill_2k, nnz_2k] = timed_offline(A2k, num_shifts, false, 5);
ref_2k = solve_lree_variant('LREE-GL2', A2k, Ls2k, gs2k, Z0_2k, T, 5e-4, 1e-8);
ref2_2k = solve_lree_variant('LREE-GL2', A2k, Ls2k, gs2k, Z0_2k, T, 1e-3, 1e-8);
self_2k = lr_schatten1_err(ref_2k.Z, ref2_2k.Z);
p1_ref_2k = real(sum(conj(ref_2k.Z) .* (P1_2k * ref_2k.Z), 'all'));
p2_ref_2k = real(sum(conj(ref_2k.Z) .* (P2_2k * ref_2k.Z), 'all'));
fprintf('  [m=2048] A_nnz=%d, lu_nnz=%d (%.2fx), t_off=%.1fms, C12=%.1f, self=%.2e, P1/P2=%.4f/%.4f\n', ...
    nnz(A2k), nnz_2k, fill_2k, t_off_2k * 1e3, c12_2k, self_2k, p1_ref_2k, p2_ref_2k);

adi_taus = [0.25, 0.125, 0.0625, 0.03125];
adi_rows_2k = cell(numel(adi_taus), 1);
for ti = 1:numel(adi_taus)
    tau = adi_taus(ti);
    n_reps = 5 - 2 * (tau < 0.05);
    ra = run_timed_solver(@() solve_lr_adi_free(A2k, Ls2k, gs2k, Z0_2k, T, tau, eps_cmp, eta_adi, sh2k, lu2k, ...
        'offline_time', t_off_2k, 'c12', c12_2k, 'j_max', j_max), n_reps);
    p1a = real(sum(conj(ra.Z) .* (P1_2k * ra.Z), 'all'));
    p2a = real(sum(conj(ra.Z) .* (P2_2k * ra.Z), 'all'));
    e = struct('tau', tau, 'failed', ra.failed, 'err1', lr_schatten1_err(ra.Z, ref_2k.Z), ...
        'time_online', ra.time_online, 'mean_adi_iters', ra.mean_adi_iters, ...
        'max_rank', ra.max_rank, 'max_rW', ra.max_rW, 'max_E_minus', ra.max_E_minus, ...
        'max_tr_drift', ra.max_tr_drift, 'n_refinements', ra.n_refinements, 'P1', p1a, 'P2', p2a);
    adi_rows_2k{ti} = e;
    fprintf('    ADI tau=%.5f: err=%.4f, t=%.3fs, k=%.1f, r=%d/%d, dr=%.2e, Em=%.2e, ref=%d, P1/P2=%.4f/%.4f\n', ...
        tau, e.err1, e.time_online, e.mean_adi_iters, e.max_rank, e.max_rW, e.max_tr_drift, e.max_E_minus, e.n_refinements, p1a, p2a);
end

q_specs = {
    'LREE',      'LREE',      [0.25, 0.0625, 0.015625, 0.0078125, 0.00390625, 0.001953125, 0.0009765625];
    'LREE-Trap', 'LREE_Trap', [0.25, 0.0625, 0.015625, 0.0078125, 0.00390625, 0.001953125];
    'LREE-Mid',  'LREE_Mid',  [0.25, 0.0625, 0.015625, 0.0078125, 0.00390625, 0.001953125, 0.0009765625];
    'LREE-GL2',  'LREE_GL2',  [0.25, 0.0625, 0.015625, 0.0078125, 0.00390625, 0.001953125]};
quad_2k = struct();
for qi = 1:size(q_specs, 1)
    vname = q_specs{qi, 1}; vkey = q_specs{qi, 2}; tlist = q_specs{qi, 3};
    qrows = cell(numel(tlist), 1);
    for ti = 1:numel(tlist)
        tau = tlist(ti);
        n_reps = 5 - 2 * (tau <= 0.004);
        rb = run_timed_solver(@() solve_lree_variant(vname, A2k, Ls2k, gs2k, Z0_2k, T, tau, eps_cmp), n_reps);
        p1b = real(sum(conj(rb.Z) .* (P1_2k * rb.Z), 'all'));
        p2b = real(sum(conj(rb.Z) .* (P2_2k * rb.Z), 'all'));
        qrows{ti} = struct('tau', tau, 'err1', lr_schatten1_err(rb.Z, ref_2k.Z), ...
            'time_online', rb.time_online, 'max_tr_drift', rb.max_tr_drift, ...
            'max_rank', rb.max_rank, 'P1', p1b, 'P2', p2b);
        fprintf('    %-9s tau=%.6f: err=%.4f, t=%.3fs, dr=%.3f, r=%d, P1/P2=%.4f/%.4f\n', ...
            vname, tau, qrows{ti}.err1, qrows{ti}.time_online, qrows{ti}.max_tr_drift, qrows{ti}.max_rank, p1b, p2b);
    end
    quad_2k.(vkey) = qrows;
end

data = struct('kappa_q', kappa_q, 'T', T, 'eps_cmp', eps_cmp, 'eta_adi', eta_adi, ...
    'm128', struct('m', 128, 'norm_A2', nA_128, 'C12', c12_128, 'lu_fillin', fill_128, ...
        'lu_nnz', nnz_128, 't_offline', t_off_128, 'ref_self_check', self_128, ...
        'P1_ref', p1_ref_128, 'P2_ref', p2_ref_128, 'rows', {rows_128}), ...
    'm2048', struct('m', 2048, 'A_nnz', nnz(A2k), 'lu_nnz', nnz_2k, 'lu_fillin', fill_2k, ...
        'C12', c12_2k, 't_offline', t_off_2k, 'ref_self_check', self_2k, ...
        'P1_ref', p1_ref_2k, 'P2_ref', p2_ref_2k, 'LR_ADI_FREE', {adi_rows_2k}, 'baselines', quad_2k));
save_json(fullfile(res_dir, 'exp5_fast_reset_jc.json'), data);
end
