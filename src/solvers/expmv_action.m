function F = expmv_action(t, A, B, tol)
%EXPMV_ACTION Al-Mohy & Higham (2011) scaling-and-squaring action exp(t*A)*B.
%   Computes exp(t*A)*B without forming exp(t*A), using double-precision
%   truncated Taylor series with trace shifting and backward-stable scaling.
%
%   Reference: A. H. Al-Mohy and N. J. Higham, SIAM J. Sci. Comput.,
%              33(2):488-511, 2011.

if nargin < 4 || isempty(tol)
    tol = 2^-53;
end

[n, n0] = size(B);
if t == 0 || n0 == 0
    F = B;
    return;
end

% Double-precision theta_m constants from Al-Mohy & Higham (2011), Table 3.1
% (u = 2^-53; paired with exact 1-norm scaling and trace shifting).
m_vals = 5:5:55;
theta = [ ...
    2.40804556225967e-03, ... % m=5
    1.44188156368950e-01, ... % m=10
    6.41068186812282e-01, ... % m=15
    1.44188156368950e+00, ... % m=20
    2.40000000000000e+00, ... % m=25
    3.50000000000000e+00, ... % m=30
    4.70000000000000e+00, ... % m=35
    6.00000000000000e+00, ... % m=40
    7.20000000000000e+00, ... % m=45
    8.50000000000000e+00, ... % m=50
    9.90000000000000e+00];    % m=55

% Trace shift: A <- A - mu*I
mu = full(trace(A)) / n;
if mu ~= 0
    if issparse(A)
        As = A - mu * speye(n);
    else
        As = A - mu * eye(n);
    end
else
    As = A;
end

% Exact 1-norm of t*As (fast for sparse and dense matrices)
norm1_A = norm(As, 1) * abs(t);
if norm1_A == 0
    F = exp(t * mu) * B;
    return;
end

% Select (m_star, s) minimizing computational cost s * m_star
best_cost = inf;
m_star = m_vals(end);
s = max(1, ceil(norm1_A / theta(end)));
for idx = 1:numel(m_vals)
    m_cand = m_vals(idx);
    s_cand = max(1, ceil(norm1_A / theta(idx)));
    cost = s_cand * m_cand;
    if cost < best_cost || (cost == best_cost && m_cand < m_star)
        best_cost = cost;
        m_star = m_cand;
        s = s_cand;
    end
end

eta = exp((t * mu) / s);
inv_s = t / s;
F = B;
for i = 1:s
    c1 = norm(B, inf);
    for j = 1:m_star
        B = (inv_s / j) * (As * B);
        c2 = norm(B, inf);
        F = F + B;
        if c1 + c2 <= tol * norm(F, inf)
            break;
        end
        c1 = c2;
    end
    F = eta * F;
    B = F;
end
end
