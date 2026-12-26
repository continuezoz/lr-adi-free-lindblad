function out = solve_free(A, Ls, gammas, Z0, T, tau)
%SOLVE_FREE Dense Bartels-Stewart FREE baseline (Chen et al., SISC 2026).
t0 = tic;
Ad = full(A);
K = numel(Ls);
Lds = cell(K, 1);
for k = 1:K
    Lds{k} = full(Ls{k});
end
E = expm(tau * Ad);
N = round(T / tau);
rho = Z0 * Z0';
max_lyap_res = 0.0;
max_tr_drift = 0.0;
for n = 1:N
    rho_tilde = E * rho * E';
    rhs = rho_tilde - rho;
    W = sylvester(Ad, Ad', rhs);
    if n == 1
        res = norm(Ad * W + W * Ad' - rhs, 'fro');
        max_lyap_res = max(max_lyap_res, res);
    end
    rho_next = rho_tilde;
    for k = 1:K
        if gammas(k) > 0.0
            rho_next = rho_next + gammas(k) * (Lds{k} * W * Lds{k}');
        end
    end
    rho = rho_next;
    max_tr_drift = max(max_tr_drift, abs(trace(rho) - 1.0));
end
elapsed = toc(t0);
out = struct('rho', rho, 'time_online', elapsed, 'time_offline', 0.0, ...
             'max_tr_drift', max_tr_drift, 'max_lyap_res', max_lyap_res);
end
