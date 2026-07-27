clear 
clc
tic
rng('default')
m=400;
n=200;
r1=30;
r=30;
U = rand(m, r1);
V = rand(n, r1);
maxiter=10;
density=0.1;
epsilon=1e-10;
% A=sprandn(m,n,density);
sigma = sqrt(0.01);  % 标准差
noise = sigma * randn(m, n);
A=U*V'+noise;
% A=U*V';
% A=max(A,0);
% A=rand(m,n);
[Q,R]=qr(A);
% H=A*rand(n,n);
% H=max(Q*R,0);

% H=rand(m,n);
H = nndsvd_init(A, r, 'basic');   % 或者使用 'a' / 'ar'

% % Project onto rank-r manifold (Eckart-Young)
% [U, S, V] = svds(A, r);   % truncated SVD
% X1 = U * S * V';            % X1 = pi1(X0)
% % Project onto nonnegative manifold
% H = max(0, X1);            % X2 = pi2(X1)

err(1)=norm(A-H, 'fro') / norm(A, 'fro');
for i=1:maxiter
    [Q,R]=qr(H);
    Q1=Q(:,1:r);R1=R(1:r,:);
    B=Q1'*A;
    [Q,R]=qr(B);
    Q2=Q(:,1:r);R2=R(1:r,:);
    Qk=Q1*Q2;
    X = zeros(r, n);
    for j = 1:n
        a = A(:, j);                     % j-th column of A
        y0 = zeros(m, 1);                % initial dual variable (nonnegative)
        [y_opt, ~] = semi_smooth_newton(Qk, a, y0);
        x_opt = Qk' * (a + y_opt);      % primal from dual (Theorem 1)
        X(:, j) = x_opt;
    end
    H_half = Qk * X;

    %双边
    [Q,R]=qr(H_half');
    Q1=Q(:,1:r);R1=R(1:r,:);
    B=Q1'*A';
    [Q,R]=qr(B);
    Q2=Q(:,1:r);R2=R(1:r,:);
    Qhalf=Q1*Q2;
    At = A';
    Xt = zeros(r, m);
    for j = 1:m
        a = At(:, j);                    % j-th column of A^T
        y0 = zeros(n, 1);                % note: size n (number of rows of A^T)
        [y_opt, ~] = semi_smooth_newton(Qhalf, a, y0);
        x_opt = Qhalf' * (a + y_opt);
        Xt(:, j) = x_opt;
    end
    H_new = (Qhalf * Xt)';
    rel_change = norm(H_new - H, 'fro') / norm(H, 'fro');
    H = H_new;
    if rel_change < epsilon
        break;
    end
    err(i+1)=norm(A-H, 'fro') / norm(A, 'fro');
end
% semilogy(err)
fprintf('Relative square error: %.6f\n', err(end));
fprintf('Rank of H_est: %d\n', rank(H));
fprintf('Negative entries in H_est: %d\n', sum(H(:) < 0));
t=toc

re=[norm(A-H, 'fro') / norm(A, 'fro'),rank(H),sum(H(:) < 0),t]