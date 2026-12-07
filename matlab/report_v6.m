function report_v6(rdir)
% REPORT_V6  Figures and numbers for Part 3 of the v6 revision.
% Reads ../<rdir>/{sharp,finite,margin}.mat (part3_v6.m) and
% ../results_v4m/E4.mat. Writes ../figs_v6/{fig_identifiability,
% fig_finite,fig_margin}.{pdf,eps,png} and ../tables_v6/summary_v6.txt.
if nargin < 1, rdir = 'results_v6'; end
here = fileparts(mfilename('fullpath')); R = fullfile(here,'..',rdir);
fg = fullfile(here,'..','figs_v6'); tb = fullfile(here,'..','tables_v6');
if ~exist(fg,'dir'), mkdir(fg); end
if ~exist(tb,'dir'), mkdir(tb); end
fs = fopen(fullfile(tb,'summary_v6.txt'),'w'); c1 = onCleanup(@() fclose(fs));
cm = [linspace(1,0.05,256)' linspace(1,0.25,256)' linspace(1,0.55,256)'];

%% Theorem 3: sharpness
D = load(fullfile(R,'sharp.mat')); S = D.S; E = D.E;
fprintf(fs,'Theorem 3 sharpness (masks without zero columns; exh = all up to column order)\n');
fprintf(fs,'N L p | n exh | P(partition) | rank-test unique | identifiable (exact) | not | undecided | P~=unique | identifiable & ~P\n');
for c = 1:numel(S)
    s = S(c); ex = s.cls; if isfield(s,'ex') && ~isempty(s.ex), ex = s.ex; end
    fprintf(fs,'%d %d %d | %d %d | %d | %d | %d | %d | %d | %d | %d\n',s.N,s.L,s.p,s.n,s.exh, ...
        nnz(s.P),nnz(s.cls==1),nnz(ex==1),nnz(ex==2),nnz(ex==3),nnz(s.P ~= (s.cls==1)), ...
        nnz(ex==1 & ~s.P));
end
if ~isempty(E.M)
    fprintf(fs,'\nexample M:\n'); fprintf(fs,'%s\n',mat2str(E.M));
    fprintf(fs,'smallest relative distance to another range, over %d masks: %.3g\n',E.nalt,E.dmin);
    u = unique(E.wit(E.wit > 0)); fprintf(fs,'witness partitions used: %d\n',numel(u));
    Pt = rgs(size(E.M,2),2);
    for k = u', fprintf(fs,'  partition %s\n',mat2str(Pt(k,:))); end
end

%% Theorem 4: finite L
F = load(fullfile(R,'finite.mat')); ex = F.cls; if isfield(F,'ex'), ex = F.ex; end
Ns = F.Ns; qs = F.qs; Ls = F.Ls; G = F.G; pp = F.pp; n = F.n;
fprintf(fs,'\nFinite L (n = %d per cell): identifiable fraction [Wilson 95%%], rank-test open before exact decision: %d\n', ...
    n,nnz(F.cls==3));
h = figure('Visible','off','Units','inches','Position',[0 0 7.1 3.6]);
tl = tiledlayout(h,numel(Ns),numel(qs),'TileSpacing','compact','Padding','compact');
lab = {'$p=NL-1$','$p=N(L-1)$','$p=N(L-2)$','$p=N(L-3)$'}; mk = {'o-','s-','^-','d-'};
for a = 1:numel(Ns)
    for b = 1:numel(qs)
        ax = nexttile(tl); hold(ax,'on'); box(ax,'on');
        for o = 1:4
            y = nan(size(Ls)); lo = y; hi = y;
            for l = 1:numel(Ls)
                c = find(G(:,1)==a & G(:,2)==b & G(:,3)==l & G(:,4)==o);
                k = nnz(ex(c,:)==1); y(l) = k/n; [lo(l),hi(l)] = wilson(k,n);
                fprintf(fs,'N=%d q=%.1f L=%2d p=%2d: %.3f [%.3f, %.3f]  (nonzero, distinct columns %.3f)\n', ...
                    Ns(a),qs(b),Ls(l),pp(c),y(l),lo(l),hi(l),mean(F.nz(c,:)));
            end
            errorbar(ax,Ls,y,y-lo,hi-y,mk{o},'MarkerSize',4,'LineWidth',0.9,'CapSize',2);
        end
        ylim(ax,[0 1]); xlim(ax,[Ls(1)-1 Ls(end)+1]); set(ax,'XTick',Ls,'FontSize',8);
        title(ax,sprintf('$N=%d$, $q=%.1f$',Ns(a),qs(b)),'Interpreter','latex');
        if a == numel(Ns), xlabel(ax,'$L$','Interpreter','latex'); end
        if b == 1, ylabel(ax,'identifiable','Interpreter','latex'); end
        if a == 1 && b == 1
            lg = legend(ax,lab,'Interpreter','latex','FontSize',8,'Orientation','horizontal');
            lg.Layout.Tile = 'south';
        end
    end
end
out(h,fg,'fig_finite');

%% Fig. 4 redrawn: tested region outlined, untested cells gray
D4 = load(fullfile(here,'..','results_v4m','E4.mat')); Nz = D4.Ns; Lm = D4.Lm;
h = figure('Visible','off','Units','inches','Position',[0 0 7.1 2.2]);
tl = tiledlayout(h,1,numel(Nz),'TileSpacing','compact','Padding','compact');
for k = 1:numel(Nz)
    Z = D4.T{k}(:,:,1); N = Nz(k); ax = nexttile(tl);
    im = imagesc(ax,1:size(Z,2),2:Lm,Z,[0 1]); set(im,'AlphaData',~isnan(Z));
    set(ax,'YDir','normal','Color',[0.80 0.80 0.80],'FontSize',8); hold(ax,'on'); colormap(ax,cm);
    xlim(ax,[1.5 N*Lm+1.5]); ylim(ax,[1.5 Lm+0.5]);
    st = [N*(2:Lm)+1.5; N*(2:Lm)+1.5]; yy = [(2:Lm)-0.5; (2:Lm)+0.5];
    plot(ax,st(:),yy(:),'k-','LineWidth',1.0);                    % tested region
    plot(ax,[1.5 1.5],[1.5 Lm+0.5],'k-','LineWidth',1.0);
    xr = [N*(2:Lm)-0.5; N*(2:Lm)-0.5]; plot(ax,xr(:),yy(:),'r-','LineWidth',1.4);
    title(ax,sprintf('$N=%d$',N),'Interpreter','latex');
    xlabel(ax,'$p$','Interpreter','latex');
    if k == 1, ylabel(ax,'$L$','Interpreter','latex'); end
end
cb = colorbar(ax); cb.Label.String = 'fraction unique'; cb.FontSize = 8;
out(h,fg,'fig_identifiability');

%% Noise margin
Mg = load(fullfile(R,'margin.mat')); sets = {Mg.X2,Mg.X5}; nm = {'E2','E5'};
fprintf(fs,'\nNoise margin (certified instances; success = refitted true mask attains the certified cost, rel. 1e-6)\n');
ed = [0 1 2 4 8 16 inf];
h = figure('Visible','off','Units','inches','Position',[0 0 3.5 2.3]);
ax = axes(h); hold(ax,'on'); box(ax,'on'); st = {'o-','s--'}; xc = [0.5 1.5 3 6 12 24];
for k = 1:2
    X = sets{k}; c = [X.cert]'==1; X = X(c); y = [X.succ6]'==1;
    e = [X.eta]'; sm = [X.sminA]'; sk = [X.sminK]'; ca = [X.condA]'; cn = [X.cnorm]';
    fprintf(fs,'%s: certified %d, success %d (1e-4 rel: %d), ||E||_F < delta_1/2 in %d (success %d)\n', ...
        nm{k},numel(X),nnz(y),nnz([X.succ4]),nnz([X.prop]),nnz([X.prop]' & y));
    fprintf(fs,'  AUC: eta %.3f | sigma_min(A)/sigma %.3f | sigma_min(K)/sigma %.3f | 1/cond(A) %.3f | 1/cond(A normalized) %.3f\n', ...
        auc(e,y),auc(sm,y),auc(sk,y),auc(-ca,y),auc(-cn,y));
    fprintf(fs,'  eta quantiles (0 10 25 50 75 90 100): %s\n',mat2str(prctl(e,[0 10 25 50 75 90 100]),3));
    r = nan(1,numel(ed)-1); lo = r; hi = r;
    for b = 1:numel(ed)-1
        q = e >= ed(b) & e < ed(b+1); m = nnz(q);
        if m, r(b) = mean(y(q)); [lo(b),hi(b)] = wilson(nnz(y(q)),m); end
        fprintf(fs,'  eta in [%g,%g): n %d, success %d\n',ed(b),ed(b+1),m,nnz(y(q)));
    end
    ok = ~isnan(r);
    errorbar(ax,xc(ok),r(ok),r(ok)-lo(ok),hi(ok)-r(ok),st{k},'MarkerSize',4,'LineWidth',1,'CapSize',2);
end
set(ax,'XScale','log','XTick',xc,'XTickLabel',{'<1','1-2','2-4','4-8','8-16','>16'},'FontSize',8);
xlim(ax,[0.35 34]); ylim(ax,[0 1.02]);
xlabel(ax,'$\delta_1/\hat\sigma$','Interpreter','latex');
ylabel(ax,'true mask is LS optimal','Interpreter','latex');
legend(ax,{'controlled scenarios','sources ($p>N$)'},'Interpreter','latex','Location','northwest','Box','off','FontSize',7);
out(h,fg,'fig_margin');
fprintf('report_v6: written to %s and %s\n',fg,tb);
end

function a = auc(s,y)                   % Mann-Whitney AUC with average ranks
s = s(:); y = logical(y(:)); n1 = nnz(y); n0 = nnz(~y);
if n1 == 0 || n0 == 0, a = nan; return; end
[u,~,j] = unique(s); r = zeros(size(s)); [~,o] = sort(s); rk = zeros(size(s)); rk(o) = 1:numel(s);
for k = 1:numel(u), q = j==k; r(q) = mean(rk(q)); end
a = (sum(r(y)) - n1*(n1+1)/2)/(n1*n0);
end
function [l,u] = wilson(k,n)
z = 1.959963984540054; p = k/n; d = 1 + z^2/n;
c = (p + z^2/(2*n))/d; h = z*sqrt(p*(1-p)/n + z^2/(4*n^2))/d;
l = max(c-h,0); u = min(c+h,1);
end
function y = prctl(x,p)
x = sort(x(:)); k = numel(x); y = zeros(size(p));
for i = 1:numel(p)
    r = 1 + (k-1)*p(i)/100; lo = floor(r); y(i) = x(lo) + (r-lo)*(x(min(lo+1,k))-x(lo));
end
end
function Pt = rgs(p,N)
Pt = 1;
for i = 2:p
    Z = zeros(0,i);
    for r = 1:size(Pt,1)
        for g = 1:min(max(Pt(r,:))+1,N), Z(end+1,:) = [Pt(r,:) g]; end %#ok<AGROW>
    end
    Pt = Z;
end
end
function out(h,d,name)
exportgraphics(h,fullfile(d,[name '.pdf']),'ContentType','vector');
exportgraphics(h,fullfile(d,[name '.eps']),'ContentType','vector');
exportgraphics(h,fullfile(d,[name '.png']),'Resolution',150); close(h);
end
