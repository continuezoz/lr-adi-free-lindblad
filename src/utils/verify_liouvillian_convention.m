function err = verify_liouvillian_convention()
%VERIFY_LIOUVILLIAN_CONVENTION Check column-major Kronecker Liouvillian assembly.
rng(42, 'twister');
m = 4;
A = randn(m, m) + 1i * randn(m, m);
L1 = randn(m, m) + 1i * randn(m, m);
rho = randn(m, m) + 1i * randn(m, m);
gamma = 0.7;
I = speye(m);
As = sparse(A);
L1s = sparse(L1);
Lcal = kron(I, As) + kron(conj(As), I) + gamma * kron(conj(L1s), L1s);
direct = A * rho + rho * A' + gamma * (L1 * rho * L1');
vec_out = reshape(Lcal * rho(:), m, m);
err = norm(direct - vec_out, 'fro');
end
