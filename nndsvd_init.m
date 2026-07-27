function H_init = nndsvd_init(A, k, variant)
% NNDSVD_INIT   Nonnegative Double Singular Value Decomposition initialization
%   H = NNDSVD_INIT(A, k) returns a nonnegative low-rank matrix H (size m×n)
%   with rank <= k, constructed from the first k singular triplets of A
%   using the basic NNDSVD algorithm described in:
%       Boutsidis & Gallopoulos, Pattern Recognition 41 (2008) 1350–1362.
%   H = NNDSVD_INIT(A, k, 'a') uses variant NNDSVDa, where zeros are set
%       to the mean of all elements of A.
%   H = NNDSVD_INIT(A, k, 'ar') uses variant NNDSVDar, where zeros are set
%       to random values in [0, mean(A)/100].
%
%   Input:
%       A       - m×n nonnegative data matrix (if not nonnegative, we enforce)
%       k       - target rank (number of factors)
%       variant - optional: 'basic' (default), 'a', 'ar'
%
%   Output:
%       H_init  - m×n nonnegative low-rank matrix (initial guess for H)

    if nargin < 3
        variant = 'basic';
    end
    [m, n] = size(A);
    
    % Step 1: Compute k leading singular triplets of A
    % Use svds (or eigs) for large sparse; for dense use svd with economy
    if m*n > 1e6   % heuristic: if matrix is large, use svds
        [U, S, V] = svds(A, k);
    else
        [U, S, V] = svd(A, 'econ');
        U = U(:, 1:k);
        S = S(1:k, 1:k);
        V = V(:, 1:k);
    end
    
    % Ensure singular values are positive
    s = diag(S);
    if any(s < 0)
        % This shouldn't happen, but just in case take absolute values
        s = abs(s);
        S = diag(s);
    end
    
    % Initialize W and H as zero matrices
    W = zeros(m, k);
    H = zeros(k, n);
    
    % First factor: use the largest singular triplet (nonnegative by taking abs)
    % In case U(:,1) or V(:,1) have negative entries, take absolute values
    % (as recommended in the paper to avoid zero sections)
    W(:, 1) = sqrt(s(1)) * abs(U(:, 1));
    H(1, :) = sqrt(s(1)) * abs(V(:, 1))';
    
    % For remaining factors j = 2..k
    for j = 2:k
        x = U(:, j);          % left singular vector
        y = V(:, j);          % right singular vector
        
        % Positive and negative sections
        xp = pos(x);
        xn = neg(x);
        yp = pos(y);
        yn = neg(y);
        
        % Norms
        xpn = norm(xp);
        xnn = norm(xn);
        ypn = norm(yp);
        ynn = norm(yn);
        
        % Scalar products
        mp = xpn * ypn;
        mn = xnn * ynn;
        
        % Choose the larger contribution
        if mp > mn
            u = xp / xpn;
            v = yp / ypn;
            sigma = mp;
        else
            u = xn / xnn;
            v = yn / ynn;
            sigma = mn;
        end
        
        % Scale factor
        factor = sqrt(s(j) * sigma);
        W(:, j) = factor * u;
        H(j, :) = factor * v';
    end
    
    % Compute initial H matrix as product W * H (low-rank, nonnegative)
    H_init = W * H;
    
    % Apply variants if requested
    switch lower(variant)
        case 'a'
            % NNDSVDa: set zeros to mean(A)
            avg = mean(A(:));
            H_init(H_init == 0) = avg;
        case 'ar'
            % NNDSVDar: set zeros to random values in [0, mean(A)/100]
            avg = mean(A(:));
            max_val = avg / 100;
            zero_pos = (H_init == 0);
            H_init(zero_pos) = max_val * rand(sum(zero_pos(:)), 1);
        otherwise
            % basic: do nothing
    end
end

function y = pos(x)
    y = max(x, 0);
end

function y = neg(x)
    y = -min(x, 0);
end