function rhoT = compute_exact_reference(A, Ls, gammas, Z0, T)
%COMPUTE_EXACT_REFERENCE Exact rho(T) via sparse vectorized expmv_action.
m = size(A, 1);
I = speye(m);
Lcal = kron(I, A) + kron(conj(A), I);
for k = 1:numel(Ls)
    if gammas(k) > 0.0
        Lk = Ls{k};
        Lcal = Lcal + gammas(k) * kron(conj(Lk), Lk);
    end
end
rho0 = Z0 * Z0';
vT = expmv_action(T, Lcal, rho0(:), 2^-53);
rhoT = reshape(vT, m, m);
rhoT = 0.5 * (rhoT + rhoT');
end
