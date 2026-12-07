function analyze_v4()
% ANALYZE_V4  Numbers of Part 1 of the v4 revision (BEB bound), written to
% ../tables_v4/summary_v4.txt: ridge variants, cold start, comparison with
% v3, validation. Tables and figures: merge_v4 + make_outputs('results_v4m').
here = fileparts(mfilename('fullpath')); addpath(here);
R4 = fullfile(here,'..','results_v4'); R3 = fullfile(here,'..','results');
tb = fullfile(here,'..','tables_v4');
if ~exist(tb,'dir'), mkdir(tb); end
fs = fopen(fullfile(tb,'summary_v4.txt'),'w'); c1 = onCleanup(@() fclose(fs));
vn = {'main 1e-12','1e-14','1e-10','pinv','cold 1e-12'};
tolc = @(v,c0) max(1e-6*abs(v),1e-10*c0);            % certificate tolerance
tolr = @(v,c0) max(1e-4*abs(v),1e-9*c0);             % "attains the reference"

for e = [1 2]
    S = load(fullfile(R4,sprintf('B%d.mat',e))); Q = S.R; n = numel(Q);
    O = load(fullfile(R3,sprintf('E%d.mat',e))); Q3 = O.R;
    c0 = [Q.c0]'; vo = [Q.oracle]';
    fprintf(fs,'\n== E%d (n=%d) ==\n',e,n);
    V1 = arrayfun(@(q) q.V(1),Q); v1 = [V1.v]'; ce1 = [V1.cert]'==1;
    for k = 1:5
        Vk = arrayfun(@(q) q.V(k),Q); vk = [Vk.v]'; ck = [Vk.cert]'==1;
        d = (vk - v1)./tolc(v1,c0); both = ck & ce1;
        fprintf(fs,['%-11s cert %3d | mask exact %3d | both cert: max (v-vmain)/tol %+.2g, ' ...
            'min %+.2g | max corr/tol %.2g | pruning decisions changed by corr %d | ' ...
            'median time %.3g s, max %.3g s\n'], vn{k},sum(ck),sum([Vk.mk]), ...
            max([d(both);-inf]),min([d(both);inf]),max([Vk.corr]),sum([Vk.flip]), ...
            median([Vk.time]),max([Vk.time]));
        fprintf(fs,'            refit vs reported cost, max rel. diff %.2g\n', ...
            max(abs([Vk.vb]'-vk)./max(abs(vk),eps)));
    end
    % comparison with v3 (BEB = method 6 in v3)
    v3 = arrayfun(@(q) q.v(6),Q3); v3 = v3(:); c3 = [Q3.cert]'==1;
    fprintf(fs,'v3: cert %d; v4 main vs v3: cert changed %d, cost differs by > tol %d\n', ...
        sum(c3),nnz(c3~=ce1),nnz(abs(v1-v3) > tolc(v3,c0)));
    if e == 2
        s = [Q.s]'; ref = v1; ref(~ce1) = min([v1(~ce1) vo(~ce1)],[],2);
        t = tolr(ref,c0);
        fprintf(fs,'S | cert | cert, true mask costs more | BEB above true mask | time limit\n');
        for k = 1:max(s)
            q = s==k;
            fprintf(fs,'S%-2d | %2d | %2d | %2d | %2d\n',k,nnz(q&ce1), ...
                nnz(q&ce1&vo-v1>t),nnz(q&v1-vo>t),nnz(q&~ce1));
        end
        w = ce1 & vo-v1 > t;
        fprintf(fs,'certified %d/%d; certified and true mask not optimal %d\n',nnz(ce1),n,nnz(w));
        unc = ~ce1; fprintf(fs,'time limit %d; of these, true mask lower than BEB %d\n', ...
            nnz(unc),nnz(unc & v1-vo>t));
        lb = arrayfun(@(q) q.V(1).lb,Q); lb = lb(:); g = (v1-min(lb,v1))./max(v1,eps);
        fprintf(fs,'largest gap among uncertified %.1f%%\n',100*max([g(unc);0]));
        v5 = [Q.v5]'; fprintf(fs,'start improved by BEB %d/%d; LSR-ALS-F optimal where certified %d/%d\n', ...
            nnz(v1 < v5 - tolr(v5,c0)),n,nnz(ce1 & v5-v1 <= tolr(v1,c0)),nnz(ce1));
        % cold start: same certified cost?
        V5 = arrayfun(@(q) q.V(5),Q); c5 = [V5.cert]'==1; v5c = [V5.v]';
        fprintf(fs,'cold start: cert %d; both cert with different cost (> tol) %d\n', ...
            nnz(c5),nnz(c5&ce1&abs(v5c-v1)>tolc(v1,c0)));
    end
end

%% E3
S = load(fullfile(R4,'B3.mat')); Q = S.R; d = S.D; s = [Q.s]';
O = load(fullfile(R3,'E3.mat')); Q3 = O.R; tm3 = vertcat(Q3.tm);
V1 = arrayfun(@(q) q.V(1),Q); ce = [V1.cert]'; tt = [V1.time]';
lb = [V1.lb]'; v = [V1.v]'; g = (v-min(lb,v))./max(v,eps);
fprintf(fs,'\n== E3 (p L | cert n | median t LSR-ALS-F (v3), BEB v4 | max gap %% | v3 cert)\n');
Y = nan(10,2);
for k = 1:10
    q = s==k; Y(k,:) = [median(tm3(q,5)) median(tm3(q,5)+tt(q))];
    fprintf(fs,'%2d %2d | %2d %2d | %.4f %.2f | %.2f | %d\n',d(k,:),sum(ce(q)),nnz(q), ...
        Y(k,1),Y(k,2),100*max(g(q)),sum([Q3([Q3.s]==k).cert]));
end
fprintf(fs,'E3 certified %d/%d\n',sum(ce),numel(ce));

%% E5 (masks regenerated with the generator of experiments.m)
S = load(fullfile(R4,'B5.mat')); Q = S.R; snr = S.snr; Lv = S.Lv;
n5 = numel(Q)/(numel(snr)*numel(Lv)); ns = numel(snr);
hm = nan(numel(Q),1); ex = hm; id = hm;
for i = 1:numel(Q)
    iL = ceil(i/(n5*ns)); k = i-(iL-1)*n5*ns; r = k-(ceil(k/n5)-1)*n5;
    L = Lv(iL); seed = 1.1e7+1000*(r+100*iL); rng(seed,'twister'); p = 6;
    src = rand(p,2); sen = [0.2 0.2; 0.8 0.2; 0.2 0.8; 0.8 0.8];
    d2 = (sen(:,1)-src(:,1)').^2 + (sen(:,2)-src(:,2)').^2;
    A = 1./(0.2^2+d2); A = A./vecnorm(A);
    M = masks(L,p,0.5); x = 1+2*rand(p,1); F = A*(M.*x')';
    E = randn(4,L); sg = norm(F,'fro')/norm(E,'fro')*10^(-snr(Q(i).s)/20);
    B = F + sg*E; P = mbls.prep(A,B); Mb = Q(i).V(1).M;
    assert(Q(i).V(1).mk == isequal(Mb,M),'E5 generator mismatch');
    hm(i) = mean(Mb(:)==M(:)); ex(i) = sqrt(mean((mbls.solveX(P,Mb)-x).^2));
end
fprintf(fs,'\n== E5 (L SNR | n | cert | exact mask | Hamming %% | med x-RMSE | med time | BEB<=true | pinv: cert, exact)\n');
O = load(fullfile(R3,'E5.mat')); Q3 = O.R;
for iL = 1:numel(Lv)
    for k = 1:ns
        q = find([Q.iL]==iL & [Q.s]==k); V1 = arrayfun(@(z) z.V(1),Q(q));
        V4 = arrayfun(@(z) z.V(4),Q(q));
        fprintf(fs,'%2d %2d | %d | %d | %d | %.1f | %.3g | %.2f | %d | %d %d\n', ...
            Lv(iL),snr(k),numel(q),sum([V1.cert]),sum([V1.mk]),100*mean(hm(q)), ...
            median(ex(q)),median([Q(q).th]+[V1.time]), ...
            nnz([V1.mk] | [V1.v] <= [Q(q).vt].*(1+1e-6)),sum([V4.cert]),sum([V4.mk]));
    end
    q = Q([Q.iL]==iL);
    fprintf(fs,'L=%d: start has the true mask per SNR %s; max total time %.1f s\n',Lv(iL), ...
        mat2str(arrayfun(@(k) sum([q([q.s]==k).hmk]),1:ns)), ...
        max(reshape([q.th],[],1)+reshape(arrayfun(@(z) z.V(1).time,q),[],1)));
end
V1 = arrayfun(@(z) z.V(1),Q); V4 = arrayfun(@(z) z.V(4),Q);
fprintf(fs,'E5: reported vs refit cost, max rel. diff %.2g (main), %.2g (pinv)\n', ...
    max(abs([V1.vb]-[V1.v])./[V1.v]),max(abs([V4.vb]-[V4.v])./[V4.v]));
fprintf(fs,'E5: main vs v3, exact-mask count %d vs %d; cert %d vs %d\n', ...
    sum([V1.mk]),sum([Q3.mk]),sum([V1.cert]),sum([Q3.cert]));
fprintf(fs,'E5: main vs pinv, both cert %d, different mask %d\n', ...
    nnz([V1.cert]&[V4.cert]),nnz([V1.cert]&[V4.cert]&reshape(arrayfun(@(a,b) ~isequal(a.M,b.M),V1,V4),1,[])));
fprintf(fs,'E5: max corr/tol %.2g, pruning decisions changed %d\n',max([V1.corr]),sum([V1.flip]));
for k = 1:ns
    z = V1([Q.s]==k);
    fprintf(fs,'E5 SNR %d: max corr/tol %.2g, instances with changed pruning %d, cert %d\n', ...
        snr(k),max([z.corr]),nnz([z.flip]>0),sum([z.cert]));
end

%% validation table
S = load(fullfile(R4,'validate_v4.mat')); T = S.T;
fprintf(fs,'\n== validation vs exhaustive search (%d cases x %d instances)\n',height(T),T.n(1));
nm = T.Properties.VariableNames;
for c = {'cert','certCold'}
    k = find(endsWith(nm,['_' c{1}]));
    for j = k, fprintf(fs,'%s: %d/%d\n',nm{j},sum(T.(nm{j})),sum(T.n)); end
end
k = find(contains(nm,'_dev'));
for j = k, fprintf(fs,'%s: max deviation / tolerance %.3g\n',nm{j},max(T.(nm{j}))); end
fprintf(fs,'max cond(A) %.3g; min J*/c0 %.2g\n',max(T.maxCondA),min(T.minJoverC0));
end

function M = masks(L,p,q)
while true
    M = double(rand(L,p) < q);
    if all(any(M,1)) && all(any(M,2)), return; end
end
end
