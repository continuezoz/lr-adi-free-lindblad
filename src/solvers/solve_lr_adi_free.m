function out = solve_lr_adi_free(A, Ls, gammas, Z0, T, tau, eps_cmp, eta_adi, shifts, lus, varargin)
%SOLVE_LR_ADI_FREE Algorithms 1 & 2: LR-ADI-FREE with pre-compression & continuation.

p = inputParser;
addParameter(p, 'offline_time', 0.0);
addParameter(p, 'precompress_W', true);
addParameter(p, 'theta_W', 0.1);
addParameter(p, 'eps_W_override', []);
addParameter(p, 'j_max', 80);
addParameter(p, 'res_norm', 'trace');
addParameter(p, 'adaptive_refine', true);
addParameter(p, 'abort_on_em_exceed', true);
addParameter(p, 'c12', []);
addParameter(p, 'tol_exp', 2^-53);
addParameter(p, 'obs_ops', []);
addParameter(p, 'record_every', 1);
addParameter(p, 'record_diagnostics', false);
parse(p, varargin{:});
opt = p.Results;

N = round(T / tau);
K = numel(Ls);
Z = Z0;
if isempty(opt.c12)
    c12 = estimate_c12(Ls, gammas);
else
    c12 = opt.c12;
end
c12_safe = max(c12, 1e-15);
tol_exp = opt.tol_exp;

max_rank = size(Z, 2);
max_rW = 0;
max_q_raw = 0;
max_q_used = 0;
max_adi_iters = 0;
adi_iters_list = zeros(N, 1);
max_E_minus = 0.0;
max_tr_drift = 0.0;
max_tr_err_final = 0.0;
max_rel_adi_res = 0.0;
n_nonconv = 0;
n_em_exceed = 0;
n_refinements = 0;
n_expm = 0;

has_obs = ~isempty(opt.obs_ops);
if has_obs
    obs_names = fieldnames(opt.obs_ops);
    n_obs = numel(obs_names);
    hist_t = 0.0;
    hist_obs = struct();
    for oi = 1:n_obs
        nm = obs_names{oi};
        hist_obs.(nm) = real(sum(conj(Z) .* (opt.obs_ops.(nm) * Z), 'all'));
    end
    gram0 = Z' * Z;
    hist_purity = real(sum(gram0 .* conj(gram0), 'all'));
end
if opt.record_diagnostics
    hist_rank = size(Z, 2);
    hist_rW = [];
    hist_raw_p = [];
    hist_Em = [];
    hist_k = [];
    hist_tr_drift = [];
    hist_tr_err = [];
end

t0 = tic;
for n = 1:N
    rn = size(Z, 2);
    V = expmv_action(tau, A, Z, tol_exp);
    n_expm = n_expm + rn;

    F = [V, Z];
    J_diag = [-ones(rn, 1); ones(rn, 1)];
    [~, R0] = qr(F, 0);
    core0 = (R0 .* J_diag.') * R0';
    beta0 = sum(svd(core0));
    if strcmp(opt.res_norm, 'fro')
        beta0 = norm(core0, 'fro');
    elseif strcmp(opt.res_norm, 'spec')
        beta0 = norm(core0, 2);
    end

    eta_loc = eta_adi;
    if ~opt.precompress_W
        eps_W_loc = 0.0;
    elseif ~isempty(opt.eps_W_override)
        eps_W_loc = opt.eps_W_override;
    else
        eps_W_loc = opt.theta_W * eps_cmp / c12_safe;
    end

    B_cur = F;
    X_list = {};
    alpha_list = [];
    k_cur = 0;
    k_prev = -1;
    eps_W_prev = inf;
    ref_guard = 0;

    while true
        [B_cur, X_list, alpha_list, k_cur, conv, beta, rel_res] = adi_ldlh_continue( ...
            B_cur, J_diag, shifts, lus, eta_loc, beta0, X_list, alpha_list, k_cur, opt.j_max, opt.res_norm);

        rbar = numel(X_list) * (2 * rn);
        q_raw = rn + K * rbar;
        max_q_raw = max(max_q_raw, q_raw);

        if ~isempty(X_list)
            Y = [X_list{:}];
            xi_diag = zeros(rbar, 1);
            for jj = 1:numel(alpha_list)
                xi_diag((jj - 1) * 2 * rn + (1:2 * rn)) = alpha_list(jj) * J_diag;
            end
        else
            Y = zeros(size(F, 1), 0);
            xi_diag = zeros(0, 1);
        end

        if opt.precompress_W && (eps_W_loc > 0.0) && size(Y, 2) > 0
            [Y_tilde, xi_tilde, theta_disc] = precompress_hermitian(Y, xi_diag, eps_W_loc);
        else
            Y_tilde = Y;
            xi_tilde = xi_diag;
            theta_disc = 0.0;
        end

        r_w = size(Y_tilde, 2);
        blocks = cell(1, 1 + K);
        blocks{1} = V;
        xi_parts = cell(1, 1 + K);
        xi_parts{1} = ones(rn, 1);
        for k = 1:K
            blocks{k + 1} = Ls{k} * Y_tilde;
            xi_parts{k + 1} = gammas(k) * xi_tilde;
        end
        G = [blocks{:}];
        xi_hat = vertcat(xi_parts{:});

        if size(G, 2) > 4 * size(G, 1)
            S = (G .* xi_hat.') * G';
            S = 0.5 * (S + S');
            [U, D] = eig(S);
            Q = [];
        else
            [Q, R] = qr(G, 0);
            S = (R .* xi_hat.') * R';
            S = 0.5 * (S + S');
            [U, D] = eig(S);
        end

        evals = real(diag(D));
        [evals, order] = sort(evals, 'descend');
        U = U(:, order);

        q_plus = sum(evals > 0.0);
        E_minus = sum(abs(evals(evals < 0.0)));

        if (q_plus >= 1 && E_minus <= eps_cmp) || (beta0 == 0.0)
            break;
        end

        if opt.adaptive_refine && ref_guard < max(30, opt.j_max + 20)
            if ref_guard > 0 && k_cur == k_prev && eps_W_loc == eps_W_prev
                break;
            end
            can_adi = (k_cur < opt.j_max) && (beta > 0.0);
            norm_W_1 = sum(abs(xi_tilde)) + theta_disc;
            can_pre = opt.precompress_W && isempty(opt.eps_W_override) && (theta_disc > 10.0 * eps * norm_W_1) && (eps_W_loc > 0.0);
            if can_adi
                k_prev = k_cur;
                eps_W_prev = eps_W_loc;
                ref_guard = ref_guard + 1;
                n_refinements = n_refinements + 1;
                eta_loc = 0.1 * min(eta_loc, rel_res);
                if opt.precompress_W && isempty(opt.eps_W_override) && (eps_W_loc > 0.0)
                    eps_W_loc = 0.1 * eps_W_loc;
                end
                continue;
            elseif can_pre
                % ADI budget exhausted: disable pre-compression in a single pass
                k_prev = k_cur;
                eps_W_prev = eps_W_loc;
                ref_guard = ref_guard + 1;
                n_refinements = n_refinements + 1;
                eps_W_loc = 0.0;
                continue;
            end
        end

        break;
    end

    adi_iters_list(n) = k_cur;
    max_adi_iters = max(max_adi_iters, k_cur);
    max_rel_adi_res = max(max_rel_adi_res, rel_res);
    if ~conv
        n_nonconv = n_nonconv + 1;
    end
    max_rW = max(max_rW, r_w);
    max_q_used = max(max_q_used, size(G, 2));
    max_E_minus = max(max_E_minus, E_minus);

    if E_minus > eps_cmp
        n_em_exceed = n_em_exceed + 1;
        if opt.abort_on_em_exceed
            out = struct('failed', true, 'fail_step', n - 1, 'fail_E_minus', E_minus, ...
                'fail_k', k_cur, 'fail_rel_res', rel_res, 'time_online', toc(t0), ...
                'time_offline', opt.offline_time, 'max_rank', max_rank, 'max_rW', max_rW, ...
                'max_q_raw', max_q_raw, 'max_q_used', max_q_used, ...
                'max_adi_iters', max_adi_iters, 'mean_adi_iters', mean(adi_iters_list(1:n)), ...
                'max_E_minus', max_E_minus, 'n_nonconv', n_nonconv, ...
                'n_em_exceed', n_em_exceed, 'n_refinements', n_refinements);
            return;
        end
    end

    if q_plus == 0
        out = struct('failed', true, 'fail_step', n - 1, 'fail_E_minus', E_minus, ...
            'fail_k', k_cur, 'fail_rel_res', rel_res, 'fail_reason', 'q_plus == 0', ...
            'time_online', toc(t0), 'time_offline', opt.offline_time, ...
            'max_rank', max_rank, 'max_rW', max_rW, 'max_q_raw', max_q_raw, ...
            'max_q_used', max_q_used, 'max_adi_iters', max_adi_iters, ...
            'mean_adi_iters', mean(adi_iters_list(1:n)), 'max_E_minus', max_E_minus, ...
            'n_nonconv', n_nonconv, 'n_em_exceed', n_em_exceed, 'n_refinements', n_refinements);
        return;
    end

    pos_evals = evals(1:q_plus);
    tail = zeros(q_plus + 1, 1);
    for i = q_plus:-1:1
        tail(i) = tail(i + 1) + pos_evals(i);
    end
    r_next = q_plus;
    for cand = 1:q_plus
        if E_minus + tail(cand + 1) <= eps_cmp
            r_next = cand;
            break;
        end
    end

    if isempty(Q)
        Z_hat = U(:, 1:r_next) .* sqrt(pos_evals(1:r_next)).';
    else
        Z_hat = Q * (U(:, 1:r_next) .* sqrt(pos_evals(1:r_next)).');
    end
    sn = sum(pos_evals(1:r_next));
    if ~isfinite(sn) || sn <= 0.0
        out = struct('failed', true, 'fail_step', n - 1, 'fail_E_minus', E_minus, ...
            'fail_k', k_cur, 'fail_rel_res', rel_res, 'fail_reason', 'invalid s_n', ...
            'time_online', toc(t0), 'time_offline', opt.offline_time, ...
            'max_rank', max_rank, 'max_rW', max_rW, 'max_q_raw', max_q_raw, ...
            'max_q_used', max_q_used, 'max_adi_iters', max_adi_iters, ...
            'mean_adi_iters', mean(adi_iters_list(1:n)), 'max_E_minus', max_E_minus, ...
            'n_nonconv', n_nonconv, 'n_em_exceed', n_em_exceed, 'n_refinements', n_refinements);
        return;
    end
    Z = Z_hat / sqrt(sn);
    tr_err = abs(sum(abs(Z).^2, 'all') - 1.0);
    max_tr_err_final = max(max_tr_err_final, tr_err);
    max_rank = max(max_rank, r_next);
    max_tr_drift = max(max_tr_drift, abs(sn - 1.0));

    if has_obs && (mod(n, opt.record_every) == 0 || n == N)
        hist_t(end + 1) = n * tau; %#ok<AGROW>
        for oi = 1:n_obs
            nm = obs_names{oi};
            hist_obs.(nm)(end + 1) = real(sum(conj(Z) .* (opt.obs_ops.(nm) * Z), 'all'));
        end
        gram = Z' * Z;
        hist_purity(end + 1) = real(sum(gram .* conj(gram), 'all')); %#ok<AGROW>
    end
    if opt.record_diagnostics && (mod(n, opt.record_every) == 0 || n == N)
        hist_rank(end + 1) = r_next; %#ok<AGROW>
        hist_rW(end + 1) = r_w; %#ok<AGROW>
        hist_raw_p(end + 1) = rbar; %#ok<AGROW>
        hist_Em(end + 1) = E_minus; %#ok<AGROW>
        hist_k(end + 1) = k_cur; %#ok<AGROW>
        hist_tr_drift(end + 1) = abs(sn - 1.0); %#ok<AGROW>
        hist_tr_err(end + 1) = tr_err; %#ok<AGROW>
    end
end
elapsed = toc(t0);

out = struct('failed', false, 'Z', Z, 'time_online', elapsed, ...
    'time_offline', opt.offline_time, 'max_rank', max_rank, 'max_rW', max_rW, ...
    'max_q_raw', max_q_raw, 'max_q_used', max_q_used, ...
    'max_adi_iters', max_adi_iters, 'mean_adi_iters', mean(adi_iters_list), ...
    'max_E_minus', max_E_minus, 'max_tr_drift', max_tr_drift, ...
    'max_tr_err_final', max_tr_err_final, 'max_rel_adi_res', max_rel_adi_res, ...
    'n_nonconv', n_nonconv, 'n_em_exceed', n_em_exceed, ...
    'n_refinements', n_refinements, 'n_expm_vecs', n_expm);
if has_obs
    out.hist_t = hist_t;
    out.hist_obs = hist_obs;
    out.hist_purity = hist_purity;
end
if opt.record_diagnostics
    out.hist_rank = hist_rank;
    out.hist_rW = hist_rW;
    out.hist_raw_p = hist_raw_p;
    out.hist_Em = hist_Em;
    out.hist_k = hist_k;
    out.hist_tr_drift = hist_tr_drift;
    out.hist_tr_err = hist_tr_err;
end
end
