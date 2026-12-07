% VALIDATE  BEB and MILP-OA against exhaustive search on small instances,
% including p > N. Optimization Toolbox is needed for MILP-OA.
clear; clc; addpath(fileparts(mfilename('fullpath')));
D = [2 3 3; 3 3 4; 5 3 4; 2 4 3; 3 4 3; 6 4 3; 2 5 2; 3 5 2];   % N p L
fprintf(' N p L |  n  BEB cert  max rel.dev | MILP cert  max rel.dev  LB>opt  |x|>U\n');
for c = 1:size(D,1)
    N = D(c,1); p = D(c,2); L = D(c,3); n = 20; e = zeros(n,6);
    for i = 1:n
        rng(100*c+i,'twister');
        A = randn(N,p); M = double(rand(L,p)<0.5); x = (1+2*rand(p,1)).*sign(randn(p,1));
        B = A*(M.*x')' + 0.3*(2*rand(N,L)-1); P = mbls.prep(A,B);
        best = inf; xb = 0;
        for s = 0:2^(L*p)-1
            Ms = reshape(bitget(s,1:L*p),L,p);
            xs = pinv(kr(A,Ms),1e-9)*B(:); v = norm(B-A*(Ms.*xs')','fro')^2/N;
            if v < best, best = v; xb = max(abs(xs)); end
        end
        [M0,x0,v0] = mbls.als(P,zeros(p,1)+randn(p,1));
        b = mbls.bnb(P,M0,v0,60);
        vb = norm(B-A*(b.M.*(pinv(kr(A,b.M),1e-9)*B(:))')','fro')^2/N;
        q = mbls.milp(P,M0,v0,20,30);
        sc = max(best,1e-6*P.c0);
        % MILP-OA certifies only up to 1e-4*UB + 1e-9*c0; deviations are
        % scaled by max(optimum, 1e-6*c0). The random ALS start is poor on
        % purpose, so that the incumbent changes during the search.
        e(i,:) = [b.cert, abs(vb-best)/sc, q.cert, abs(q.v-best)/sc, ...
                  q.lb > best*(1+1e-6)+1e-8*P.c0, xb > 20];
    end
    k = e(:,6)==0;
    fprintf(' %d %d %d | %2d    %2d      %.1e   |   %2d       %.1e      %d      %d\n', ...
        N,p,L,n,sum(e(:,1)),max(e(:,2)),sum(e(:,3)),max(e(k,4)),sum(e(k,5)),sum(e(:,6)));
end
function K = kr(A,M)
K = reshape(permute(A,[1 3 2]).*permute(M,[3 1 2]),[],size(A,2));
end
