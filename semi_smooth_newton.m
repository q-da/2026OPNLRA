function [y_opt, hist] = semi_smooth_newton(Q, a, y0, params)
% semi_smooth_newton  solves the dual problem (7) via semismooth Newton
%   min_y>=0 theta(y) = 0.5*||Q'*(a+y)||^2 - 0.5*||a||^2
%   using the mapping F(y) = y - Pi_+(y - G(y)), G(y)=Q Q'(a+y)
% Input:
%   Q      - m x r matrix (r <= m) with orthonormal columns
%   a      - m x 1 vector
%   y0     - initial guess (nonnegative)
%   params - optional parameters structure
% Output:
%   y_opt  - optimal dual variable
%   hist   - history of ||F(y)|| (optional)

    if nargin < 4
        params = struct();
    end
    % Default parameters
    rho   = get_params(params, 'rho', 0.5);
    eta   = get_params(params, 'eta', 1e-6);
    gamma = get_params(params, 'gamma', 1e-20);
    delta = get_params(params, 'delta', 1e-4);
    tol   = get_params(params, 'tol', 1e-1);
    maxit = get_params(params, 'maxit', 10);

    m = size(Q, 1);
    y = max(y0, 0);   % ensure nonnegative

    % Define G(y) and F(y) **in correct order**
    G = @(y) Q * (Q' * (a + y));        % gradient of theta
    F = @(y) y - max(y - G(y), 0);      % F(y) = y - Pi_+(y-G(y))

    hist = zeros(maxit+1,1);
    hist(1) = norm(F(y));
    
    for k = 1:maxit
        if hist(k) <= tol
            break;
        end

        % ---- Compute Newton direction ----
        Fk = F(y);
        % Choose a specific element of ∂F
        My = diag( (y - G(y)) > 0 );   % M_ii = 1 if >0, else 0
        J = speye(m) - My * (speye(m) - Q * Q');
        % Solve J d = -Fk
        d = solve_J(J, My, Q, -Fk);

        % ---- Check descent condition ----
        if (norm(Fk + J*d) > min(eta, norm(Fk)) * norm(Fk)) || (d'*Fk <= -gamma * (d'*d))
            d = -Fk;   % fallback to steepest descent direction
        end

        % ---- Armijo line search ----
        theta = @(y) 0.5 * norm(Q'*(a+y))^2 - 0.5 * norm(a)^2;
        step = 1.0;
        for s = 0:10
            y_try = max(y + step * d, 0);
            if theta(y_try) - theta(y) <= delta * step * (d' * Fk)
                break;
            end
            step = step * rho;
        end
        
        y = max(y + step * d, 0);
        % if norm(d,'fro')<1e-2
        %     break
        % end
        hist(k+1) = norm(F(y));
    end
    y_opt = y;
end