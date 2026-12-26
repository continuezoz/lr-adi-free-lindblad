function [Y_tilde, xi_tilde, theta_disc] = precompress_hermitian(Y, xi_diag, eps_W)
%PRECOMPRESS_HERMITIAN Exact Schatten-1 indefinite Hermitian pre-compression.
%   Compresses W = Y * diag(xi_diag) * Y' to Y_tilde * diag(xi_tilde) * Y_tilde'
%   with ||W - W_tilde||_1 = theta_disc <= eps_W.

[m, rbar] = size(Y);
if rbar == 0
    Y_tilde = zeros(m, 0);
    xi_tilde = zeros(0, 1);
    theta_disc = 0.0;
    return;
end

xi_row = xi_diag(:).';
if rbar > 4 * m
    S = (Y .* xi_row) * Y';
    S = 0.5 * (S + S');
    [U, D] = eig(S);
    Q = [];
else
    [Q, R] = qr(Y, 0);
    S = (R .* xi_row) * R';
    S = 0.5 * (S + S');
    [U, D] = eig(S);
end

evals = real(diag(D));
abs_ev = abs(evals);
[abs_ev, order] = sort(abs_ev, 'descend');
evals = evals(order);
U = U(:, order);

if eps_W <= 0.0
    keep = sum(abs_ev > 0.0);
    if keep == 0
        Y_tilde = zeros(m, 0);
        xi_tilde = zeros(0, 1);
        theta_disc = 0.0;
        return;
    end
    if isempty(Q)
        Y_tilde = U(:, 1:keep);
    else
        Y_tilde = Q * U(:, 1:keep);
    end
    xi_tilde = evals(1:keep);
    theta_disc = 0.0;
    return;
end

p_tilde = numel(abs_ev);
tail = zeros(p_tilde + 1, 1);
for i = p_tilde:-1:1
    tail(i) = tail(i + 1) + abs_ev(i);
end

r_w = p_tilde;
for cand = 0:p_tilde
    if tail(cand + 1) <= eps_W
        r_w = cand;
        break;
    end
end

if r_w == 0
    Y_tilde = zeros(m, 0);
    xi_tilde = zeros(0, 1);
    theta_disc = tail(1);
    return;
end

if isempty(Q)
    Y_tilde = U(:, 1:r_w);
else
    Y_tilde = Q * U(:, 1:r_w);
end
xi_tilde = evals(1:r_w);
theta_disc = tail(r_w + 1);
end
