function [err, H, rel_change] = EPRN(A, r, maxiter, epsilon)
% EPRN  Exact Projection via Newton for Nonnegative Low-Rank Approximation
%
%   [err, H, rel_change] = EPRN(A, r, maxiter, epsilon) computes a 
%   nonnegative low-rank approximation H of the data matrix A using the 
%   Exact Projection via Newton (EPRN) algorithm.
%
%   Unlike DQRP, EPRN enforces nonnegativity directly within the low-rank
%   projection by solving a constrained least-squares subproblem exactly.
%   This is achieved via a semismooth Newton method on the dual problem,
%   ensuring monotonic decrease of the objective and higher accuracy.
%
% Inputs:
%   A        - m x n data matrix (real-valued, not necessarily nonnegative)
%   r        - target rank (positive integer, r <= min(m,n))
%   maxiter  - maximum number of outer iterations (recommended: 200)
%   epsilon  - stopping tolerance for relative change in H (recommended: 1e-3)
%
% Outputs:
%   err       - vector of relative square errors at each iteration
%   H         - m x n nonnegative low-rank approximation of A (rank <= r)
%   rel_change - vector of relative changes of H at each iteration
%
% Notes:
%   - This function calls semi_smooth_newton.m for each column/row subproblem.
%   - Default parameters for semi_smooth_newton: 
%         rho=0.5, eta=1e-6, gamma=1e-20, delta=1e-4, tol=1e-10
%
% References:
%   [1] K. Liang, J. Chen, J. Zhang, "Orthogonal Projection Based Methods 
%       for Nonnegative Low-Rank Approximation," 2026.
%
% Example:
%   A = randn(100,80);
%   [err, H, rel] = EPRN(A, 10, 50, 1e-3);
%   rse = norm(A-H,'fro')/norm(A,'fro');
%
% See also: DQRP, semi_smooth_newton, nndsvd_init

% -------------------------------------------------------------------------
% Initialisation
% -------------------------------------------------------------------------
[m, n] = size(A);

% NNDSVD initialisation provides a nonnegative rank-r starting point
% Alternative initialisations (commented):
%   H = max(A, 0);                     % direct nonnegative projection
%   H = rand(m, n);                    % random initialisation
%   [U, S, V] = svds(A, r);            % truncated SVD + nonnegative projection
%   H = max(U * S * V', 0);
H = nndsvd_init(A, r, 'basic');

err(1) = norm(A - H, 'fro') / norm(A, 'fro');   % initial RSE

% -------------------------------------------------------------------------
% Main iteration loop
% -------------------------------------------------------------------------
for i = 1:maxiter
    % ---- Step 1: Build orthonormal basis Qk from current H ----
    [Q, R] = qr(H, 'econ');
    Q1 = Q(:, 1:r);
    
    B = Q1' * A;
    [Q, R] = qr(B);
    Q2 = Q(:, 1:r);
    
    Qk = Q1 * Q2;                      % Qk is m x r, orthonormal
    
    % ---- Step 2: Solve convex subproblem (column-wise) ----
    %   min ||A - Qk * X||_F^2  s.t.  Qk * X >= 0
    X = zeros(r, n);
    for j = 1:n
        a = A(:, j);                   % j-th column of A
        y0 = zeros(m, 1);              % initial dual variable (nonnegative)
        
        [y_opt, ~] = semi_smooth_newton(Qk, a, y0);
        x_opt = Qk' * (a + y_opt);     % primal solution from dual (Theorem 1)
        
        X(:, j) = x_opt;
    end
    
    H_half = Qk * X;                   % H_{k+1/2}: nonnegative, rank <= r
    
    % ---- Step 3: Build orthonormal basis Qhalf from H_half^T ----
    [Q, R] = qr(H_half', 'econ');
    Q1 = Q(:, 1:r);
    
    B = Q1' * A';
    [Q, R] = qr(B);
    Q2 = Q(:, 1:r);
    
    Qhalf = Q1 * Q2;                   % Qhalf is n x r, orthonormal
    
    % ---- Step 4: Solve convex subproblem (row-wise, via transpose) ----
    At = A';
    Xt = zeros(r, m);
    for j = 1:m
        a = At(:, j);                  % j-th column of A^T (i.e., j-th row of A)
        y0 = zeros(n, 1);              % initial dual variable
        
        [y_opt, ~] = semi_smooth_newton(Qhalf, a, y0);
        x_opt = Qhalf' * (a + y_opt);
        
        Xt(:, j) = x_opt;
    end
    
    H_new = (Qhalf * Xt)';             % H_{k+1}: nonnegative, rank <= r
    
    % ---- Step 5: Check convergence ----
    rel_change(i) = norm(H_new - H, 'fro') / norm(H, 'fro');
    H = H_new;
    
    if rel_change(i) < epsilon
        break;
    end
    
    err(i+1) = norm(A - H, 'fro') / norm(A, 'fro');
end

% ensure final output is nonnegative (safeguard, though already satisfied)
% H = max(H, 0);

% trim outputs to actual iteration count
err = err(1:length(rel_change)+1);
end