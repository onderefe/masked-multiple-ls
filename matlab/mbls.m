classdef mbls
% MBLS  Masked binary least squares with a shared coefficient vector.
%   J(M,x) = (1/N)*sum_l ||b_l - A*(m_l.*x)||^2,  M in {0,1}^(L x p).
% (The paper writes the rows of M as datasets and its columns as regressors.)
% Origin of the methods (see the paper):
%   als  : ILSE of Talwar et al. (1996) with the structure A*diag(x)
%   bnb  : branch-estimate-bound of Xu et al. (2008), same structure
%   milp : outer approximation with a McCormick (big-U) linearisation
%   pso  : real PSO for x + binary (sigmoid) PSO for M
%   gami : MATLAB "ga" with integer constraints
% Requires R2022a+ (pagemldivide). Optimization Toolbox: milp.
% Global Optimization Toolbox: gami. No toolbox for the other methods.
methods (Static)
    function P = prep(A,B)
        [P.N,P.p] = size(A); P.L = size(B,2);
        P.G = A'*A/P.N; P.H = A'*B/P.N;              % p x p, p x L
        P.cl = sum(B.^2,1)/P.N; P.c0 = sum(P.cl);
        Q = orth(A); P.gl = sum((Q'*B).^2,1)/P.N;    % unrestricted LS gain
        P.Th = (pinv(A)*B)';                         % L x p, per-dataset LS
        P.C = double(dec2bin(0:2^P.p-1,P.p)=='1');   % all 2^p masks
    end
    function v = cost(P,M,x)
        Z = M.*x(:)';
        v = P.c0 - 2*sum(Z'.*P.H,'all') + sum((Z*P.G).*Z,'all');
    end
    function x = solveX(P,M)
        x = pinv(P.G.*(M'*M))*sum(M'.*P.H,2);
    end
    function M = bestM(P,x)                          % exact, 2^p per dataset
        Z = P.C.*x(:)';
        [~,i] = min(sum((Z*P.G).*Z,2) - 2*Z*P.H,[],1);
        M = P.C(i,:);
    end
    function x0 = lsr(P)
    % LS ranking: for each regressor, fit {0,x_j} to the L separate LS
    % coefficients (exact 1-D problem solved by sorting).
        x0 = zeros(P.p,1); c = (1:P.L)';
        for j = 1:P.p
            b = -inf;
            for s = {sort(P.Th(:,j),'descend'), sort(P.Th(:,j),'ascend')}
                cs = cumsum(s{1}); [v,k] = max(cs.^2./c);
                if v > b, b = v; x0(j) = cs(k)/k; end
            end
        end
    end
    function [M,x,v] = als(P,x)
        vp = inf;
        for it = 1:500
            M = mbls.bestM(P,x); x = mbls.solveX(P,M); v = mbls.cost(P,M,x);
            if vp - v <= 1e-12*max(1,v), break; end
            vp = v;
        end
    end
    function [Mb,xb,vb] = alsMulti(P,n,lim)
        vb = inf; Mb = []; xb = [];
        for s = 1:n
            [M,x,v] = mbls.als(P,-lim+2*lim*rand(P.p,1));
            if v < vb, vb = v; Mb = M; xb = x; end
        end
    end
    function [M,x,v] = flip(P,M,x,v)
    % Best single-bit flip with x eliminated, followed by ALS.
        p = P.p; n = P.L*p;
        for it = 1:500
            S = M'*M; h = sum(M'.*P.H,2);
            Q = repmat(S,1,1,n); hh = repmat(h,1,1,n);
            for l = 1:P.L
                for j = 1:p
                    k = (l-1)*p + j; e = M(l,:); e(j) = 1-e(j);
                    Q(:,:,k) = S - M(l,:)'*M(l,:) + e'*e;
                    hh(j,1,k) = h(j) + (1-2*M(l,j))*P.H(j,l);
                end
            end
            [fm,k] = min(P.c0 - mbls.gain(P,Q,hh));
            if fm >= v - 1e-10*max(1,v), break; end
            l = ceil(k/p); j = k-(l-1)*p; M2 = M; M2(l,j) = 1-M2(l,j);
            [M2,x2,v2] = mbls.als(P,mbls.solveX(P,M2));
            if v2 >= v - 1e-12*max(1,v), break; end
            M = M2; x = x2; v = v2;
        end
    end
    function g = gain(P,Q,hh)                        % h'*(G.*S)^+*h, pagewise
        r = 1e-12*trace(P.G)/P.p;
        X = pagemldivide(P.G.*Q + r*eye(P.p), hh);
        g = reshape(sum(X.*hh,1),[],1);
    end
    function [g,n2] = gainR(P,Q,hh,r)
    % g = h'*(G.*S + r*I)^(-1)*h and n2 = ||x_r||^2, pagewise. With r = 0
    % the pseudoinverse is used (pagesvd, default rank tolerance); n2 = 0.
        if r > 0
            X = pagemldivide(P.G.*Q + r*eye(P.p), hh);
            g = reshape(sum(X.*hh,1),[],1); n2 = reshape(sum(X.^2,1),[],1);
        else
            [U,S] = pagesvd(P.G.*Q); s = sum(S,2);                     % p x 1 x K
            tl = size(Q,1)*eps(max(s,[],1)); s(s <= tl) = inf;
            c = pagemtimes(U,'transpose',hh,'none');                  % p x 1 x K
            g = reshape(sum(c.^2./s,1),[],1); n2 = zeros(size(g));
        end
    end
    function o = bnb(P,M0,v0,tmax,rs)
    % Depth-first search. Lower bound: joint LS cost of the fixed datasets
    % plus the separate unrestricted LS cost of the remaining ones.
    % Certificate tolerance: max(1e-6*J, 1e-10*c0), floating point.
    % v4: the node matrix gets the ridge r = rs*tr(G)/p (default 1e-12).
    % The ridge can only raise the computed bound. The bound is lowered by
    % 2*r*||x_r||^2, which covers the ridge effect whenever every nonzero
    % eigenvalue of the node matrix is at least r (see the paper). rs = 0
    % uses the pseudoinverse instead. Leaves are compared by the cost of
    % the least-squares refit, so the reported cost is that refit cost.
    % v0 = inf starts without an incumbent.
        if nargin < 5, rs = 1e-12; end
        p = P.p; L = P.L; K = size(P.C,1); t0 = tic; r = rs*trace(P.G)/p;
        [gl,ord] = sort(P.gl,'descend'); H = P.H(:,ord);
        rem = [fliplr(cumsum(fliplr(gl))) 0];        % sum_{l>d} gl
        MM = reshape(P.C',p,1,K).*reshape(P.C',1,p,K);
        if isempty(M0), M0 = zeros(L,p); end
        o = struct('v',v0,'M',M0,'nodes',0,'cert',true,'corr',0,'flip',0,'leaves',0);
        % The tolerance follows the CURRENT incumbent. A tolerance frozen at
        % v0 can prune the optimum after a poor start (see validate.m).
        tolf = @(v) min(max(1e-6*abs(v),1e-10*P.c0),realmax)*isfinite(v);
        st = struct('d',0,'S',zeros(p),'h',zeros(p,1),'m',[],'lb',P.c0-rem(1));
        pruned = inf;                                % smallest pruned bound
        while ~isempty(st)
            nd = st(end); st(end) = []; tol = tolf(o.v);
            if nd.lb >= o.v - tol, pruned = min(pruned,nd.lb); continue; end
            if toc(t0) > tmax, o.cert = false; st(end+1) = nd; break; end %#ok<AGROW>
            o.nodes = o.nodes + 1; d = nd.d + 1;
            Q = nd.S + MM;
            hh = nd.h + reshape((P.C.*H(:,d)')',p,1,K);
            [g,n2] = mbls.gainR(P,Q,hh,r);
            c = 2*r*n2; lb = P.c0 - g - c - rem(d+1);
            if isfinite(o.v)                         % diagnostics of the correction
                o.corr = max(o.corr, max(c)/tolf(o.v));
                th = o.v - tolf(o.v); o.flip = o.flip + nnz(lb < th & lb + c >= th);
            end
            if d == L
                [ls,s] = sort(lb);
                for i = 1:K
                    if ls(i) >= o.v - tolf(o.v), pruned = min(pruned,ls(i)); break; end
                    Mf = zeros(L,p); Mf(ord,:) = P.C([nd.m s(i)],:);
                    v = mbls.cost(P,Mf,mbls.solveX(P,Mf)); o.leaves = o.leaves + 1;
                    if v < o.v - tolf(o.v), o.v = v; o.M = Mf;
                    else, pruned = min(pruned,v); end
                end
            else
                [ls,s] = sort(lb,'descend'); kp = ls < o.v - tol;
                if any(~kp), pruned = min(pruned,min(ls(~kp))); end
                for i = find(kp)'
                    k = s(i);
                    st(end+1) = struct('d',d,'S',Q(:,:,k),'h',hh(:,:,k), ...
                                       'm',[nd.m k],'lb',ls(i)); %#ok<AGROW>
                end
            end
        end
        o.lb = min([o.v pruned]); if ~o.cert, o.lb = min([o.lb st.lb]); end
        o.time = toc(t0);
    end
    function o = milp(P,M0,v0,U,tmax)
    % Outer approximation. z_lj = m_lj*x_j with |x_j| <= U; convex quadratic
    % fit replaced by tangent cuts. Optimality refers to the box |x| <= U.
    % Gap tolerance: 1e-4*UB. The relaxation is solved by intlinprog.
        t0 = tic; p = P.p; L = P.L; n = L*p;
        ix = 1:p; iz = p+(1:n); im = p+n+(1:n); it = p+2*n+(1:L); nv = it(end);
        I = speye(n); X = repmat(speye(p),L,1); Z0 = sparse(n,L); Zx = sparse(n,p);
        Aq = [Zx  I -U*I Z0; Zx -I -U*I Z0; -X I U*I Z0; X -I U*I Z0];
        bq = [zeros(2*n,1); U*ones(2*n,1)];
        f = zeros(nv,1); f(it) = 1;
        lb = [-U*ones(p+n,1); zeros(n,1); max(P.cl-P.gl,0)'];
        ub = [ U*ones(p+n,1); ones(n,1); inf(L,1)];
        [Aq,bq] = addcuts(Aq,bq,P.Th);
        o = struct('v',v0,'M',M0,'cert',false,'lb',sum(lb(it)),'iter',0);
        x0 = mbls.solveX(P,M0); [Aq,bq] = addcuts(Aq,bq,M0.*x0');
        while true
            left = tmax - toc(t0);
            if left < 0.5, break; end
            op = optimoptions('intlinprog','Display','off','MaxTime',left, ...
                              'RelativeGapTolerance',1e-5);
            [y,fv,ef,ou] = intlinprog(f,im,Aq,bq,[],[],lb,ub,op);
            o.iter = o.iter + 1;
            if isempty(y), break; end
            if isempty(ou.absolutegap), ag = 0; else, ag = ou.absolutegap; end
            o.lb = max(o.lb, fv - ag);
            M = round(reshape(y(im),p,L)'); x = mbls.solveX(P,M);
            v = mbls.cost(P,M,x);
            if v < o.v && all(abs(x) <= U), o.v = v; o.M = M; end
            if o.v - o.lb <= 1e-4*o.v + 1e-9*P.c0, o.cert = true; break; end
            if ef ~= 1, break; end
            [Aq,bq] = addcuts(Aq,bq,reshape(y(iz),p,L)');
            [Aq,bq] = addcuts(Aq,bq,M.*x');
        end
        o.time = toc(t0);
        function [Aq,bq] = addcuts(Aq,bq,Z)          % Z: L x p points
            g = 2*(Z*P.G - P.H');                    % gradients
            c = sum((Z*P.G).*Z,2) - 2*sum(Z.*P.H',2) + P.cl' - sum(g.*Z,2);
            R = sparse(repelem((1:L)',p,1),(1:n)',reshape(g',[],1),L,n);
            Aq = [Aq; sparse(L,p) R sparse(L,n) -speye(L)];
            bq = [bq; -c];
        end
    end
    function c = costPop(P,Mb,X)                     % Mb: n x Lp, X: n x p
        n = size(Mb,1);
        Z = reshape(Mb',P.p,[])'.*repelem(X,P.L,1);
        e = sum((Z*P.G).*Z,2) - 2*sum(Z.*repmat(P.H',n,1),2);
        c = P.c0 + sum(reshape(e,P.L,n),1)';
    end
    function [M,x] = pso(P,U,tmax)
        n = 150; nb = P.L*P.p; w = 0.729; c1 = 1.494; c2 = 1.494; t0 = tic;
        X = -U+2*U*rand(n,P.p); V = zeros(n,P.p);
        B = double(rand(n,nb) < 0.5); W = zeros(n,nb);
        bc = inf(n,1); bX = X; bB = B;
        while toc(t0) < tmax
            c = mbls.costPop(P,B,X); k = c < bc;
            bc(k) = c(k); bX(k,:) = X(k,:); bB(k,:) = B(k,:);
            [~,g] = min(bc);
            V = w*V + c1*rand(n,P.p).*(bX-X) + c2*rand(n,P.p).*(bX(g,:)-X);
            V = min(max(V,-U),U); X = min(max(X+V,-U),U);
            W = w*W + c1*rand(n,nb).*(bB-B) + c2*rand(n,nb).*(bB(g,:)-B);
            W = min(max(W,-4),4); B = double(rand(n,nb) < 1./(1+exp(-W)));
        end
        [~,g] = min(bc); M = reshape(bB(g,:),P.p,P.L)'; x = bX(g,:)';
    end
    function [M,x] = gami(P,U,tmax,M0,x0)
    % Optional (v5): warm start (M0,x0) as one member of the initial population.
        nb = P.L*P.p; nv = nb + P.p;
        fun = @(y) mbls.costPop(P,round(y(:,1:nb)),y(:,nb+1:end));
        op = optimoptions('ga','Display','off','PopulationSize',150, ...
            'UseVectorized',true,'MaxTime',tmax,'MaxGenerations',1e7, ...
            'MaxStallGenerations',1e7,'FunctionTolerance',0);
        if nargin > 3
            op = optimoptions(op,'InitialPopulationMatrix', ...
                [reshape(M0',1,[]) min(max(x0(:)',-U),U)]);
        end
        y = ga(fun,nv,[],[],[],[],[zeros(1,nb) -U*ones(1,P.p)], ...
               [ones(1,nb) U*ones(1,P.p)],[],1:nb,op);
        M = round(reshape(y(1:nb),P.p,P.L)'); x = y(nb+1:end)';
    end
end
end
