function [err, H, rel_change] = DQRP(A, r, maxiter, epsilon)
% DQRP  Double QR Projection for Nonnegative Low-Rank Approximation
%
%   [err, H, rel_change] = DQRP(A, r, maxiter, epsilon) computes a 
%   nonnegative low-rank approximation H of the data matrix A using the 
%   Double QR Projection (DQRP) algorithm.
%
%   The algorithm alternates between low-rank projection (via QR 
%   decompositions) and nonnegative truncation, enforcing both constraints
%   without requiring inner optimization. It is extremely fast and suitable
%   for large-scale problems where a quick approximation is sufficient.
%
% Inputs:
%   A        - m x n data matrix (real-valued, not necessarily nonnegative)
%   r        - target rank (positive integer, r <= min(m,n))
%   maxiter  - maximum number of outer iterations (recommended: 20)
%   epsilon  - stopping tolerance for relative change in H (recommended: 1e-3)
%
% Outputs:
%   err       - vector of relative square errors at each iteration
%   H         - m x n nonnegative low-rank approximation of A (rank <= r)
%   rel_change - vector of relative changes of H at each iteration
%
% References:
%   [1] K. Liang, J. Chen, J. Zhang, "Orthogonal Projection Based Methods 
%       for Nonnegative Low-Rank Approximation," 2026.
%
% Example:
%   A = randn(100,80);
%   [err, H, rel] = DQRP(A, 10, 20, 1e-3);
%   rse = norm(A-H,'fro')/norm(A,'fro');
%
% See also: EPRN, nndsvd_init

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
    % ---- Step 1: Low-rank projection (column space) ----
    % QR decomposition of current iterate H
    [Q, R] = qr(H, 'econ');
    Q1 = Q(:, 1:r);                    % orthonormal basis of col(H)
    
    % Project A onto col(H) and compute QR
    B = Q1' * A;
    [Q, R] = qr(B);
    Q2 = Q(:, 1:r);
    R2 = R(1:r, :);
    
    % Low-rank approximation (before truncation)
    H_half = Q1 * Q2 * R2;
    
    % ---- Step 2: Nonnegative truncation ----
    H_half = max(H_half, 0);
    
    % ---- Step 3: Low-rank projection (row space, via transpose) ----
    [Q, R] = qr(H_half', 'econ');
    Q1 = Q(:, 1:r);
    
    B = Q1' * A';
    [Q, R] = qr(B);
    Q2 = Q(:, 1:r);
    R2 = R(1:r, :);
    
    H1 = Q1 * Q2 * R2;
    H_new = max(H1', 0);
    
    % ---- Step 4: Check convergence ----
    rel_change(i) = norm(H_new - H, 'fro') / norm(H, 'fro');
    H = H_new;
    
    if rel_change(i) < epsilon
        break;
    end
    
    err(i+1) = norm(A - H, 'fro') / norm(A, 'fro');
end

% ensure final output is nonnegative (safeguard)
H = max(H, 0);

% trim outputs to actual iteration count
err = err(1:length(rel_change)+1);
end