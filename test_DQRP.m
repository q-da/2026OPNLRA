clear 
clc
tic
rng('default')
m=400;
n=200;
r1=30;
r=50;
U = rand(m, r1);
V = rand(n, r1);
maxiter=200;
density=0.1;
epsilon=1e-10;
% A=sprandn(m,n,density);
% A=U*V';
% 2. 生成均值0、方差0.1高斯噪声矩阵
sigma = sqrt(0.01);  % 标准差
noise = sigma * randn(m, n);
A=U*V'+noise;

% A=U*V';

% A=max(A,0);
% A=rand(m,n);
% [Q1,R1]=qr(A);
% [Q2,R2]=qr(A');
% H=A;
% H=max(Q*R,0);

% H=rand(m,n);
H = nndsvd_init(A, r, 'basic');   % 或者使用 'a' / 'ar'

% % Project onto rank-r manifold (Eckart-Young)
% [U, S, V] = svds(A, r);   % truncated SVD
% X1 = U * S * V';            % X1 = pi1(X0)
% % Project onto nonnegative manifold
% H = max(0, X1);            % X2 = pi2(X1)

err(1)=norm(A-H, 'fro') / norm(A, 'fro');

errkkt(1)=norm(min(max(A-H,0),H),'fro');
for i=1:maxiter
    [U,~,~]=svd(H,'econ');
    U1=U(:,1:r);
    B=U1'*A;
    [U,S,V]=svd(B,'econ');
    U2=U(:,1:r);S2=S(1:r,1:r);V2=V(:,1:r);
    % U2=U;S2=S;V2=V;
    H_half=U1*U2*S2*V2';
    H_half=max(H_half,0);

    %双边
    [U,~,~]=svd(H_half,'econ');
    U1=U(:,1:r);
    B=U1'*A;
    [U,S,V]=svd(B,'econ');
    U2=U(:,1:r);S2=S(1:r,1:r);V2=V(:,1:r);
    % U2=U;S2=S;V2=V;
    H1=U1*U2*S2*V2';
    H_new=max(H1,0);
    rel_change = norm(H_new - H, 'fro') / norm(H, 'fro');
    H = H_new;
    if rel_change < epsilon
        break;
    end
    
    err(i+1)=norm(A-H, 'fro') / norm(A, 'fro');
    errkkt(i+1)=norm(min(max(A-H,0),H),'fro');
end
% semilogy(err)
% semilogy(errkkt)
fprintf('Relative square error: %.6f\n', err(end));
fprintf('Rank of H_est: %d\n', rank(H));
fprintf('Negative entries in H_est: %d\n', sum(H(:) < 0));
t=toc

re=[err(end),rank(H),sum(H(:) < 0),t]
rank(H),rank(H,1e-10)
% H=A;
% e(1)=norm(A-H, 'fro') / norm(A, 'fro');
% for i=1:100
% [u,s,v]=svds(H,r);
% H=max(u*s*v',0);
% e(i+1)=norm(A-H, 'fro') / norm(A, 'fro');
% end
% figure
% semilogy(e)