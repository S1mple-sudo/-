%% unit test for the rewritten (iterative, no shared state) JPDA
clear; clc;

fprintf('--- case 1: 2 tracks, no detection conflicts ---\n');
[b,b0] = jpda_it({[3], [4 5]}, {1e-8, [8e-9 3e-9]}, 2, 0.8, 1.6e-12);
fprintf('beta = {%s, %s}  beta0 = %s\n\n', mat2str(b{1},4), mat2str(b{2},4), mat2str(b0,4));

fprintf('--- case 2: both tracks share detection 3 (ambiguity) ---\n');
[b,b0] = jpda_it({[3], [3 4]}, {9e-9, [8e-9 2e-9]}, 2, 0.8, 1.6e-12);
fprintf('beta = {%s, %s}  beta0 = %s\n', mat2str(b{1},4), mat2str(b{2},4), mat2str(b0,4));
fprintf('  (assigned weights per track should sum to 1-beta0)\n\n');

fprintf('--- case 3: 4 tracks, 1 candidate each ---\n');
[b,b0] = jpda_it({[1],[2],[3],[4]}, {1e-8,2e-8,1e-8,3e-8}, 4, 0.55, 1.3e-12);
for k=1:4, fprintf('  track%d: beta=%s beta0=%.3g\n', k, mat2str(b{k},3), b0(k)); end

fprintf('\n--- case 4: track with no candidate ---\n');
[b,b0] = jpda_it({[],[2]}, {[], [1e-8]}, 2, 0.8, 1.6e-12);
fprintf('  beta0 = %s (expect [1 0])\n', mat2str(b0,3));

%% ---------------------------------------------------------------
function [beta,beta0] = jpda_it(cand,qall,nT,Pd,lam)
beta=cell(1,nT); beta0=ones(1,nT);
nCand=cellfun(@numel,cand);
if nT==0 || all(nCand==0), return; end
if nT>6 || prod(1+nCand) > 20000
    for k=1:nT
        if isempty(cand{k}), continue; end
        q=qall{k}; a=(lam/Pd)*max(1e-9,(1-Pd));
        beta{k}=q./(a+sum(q)); beta0(k)=a/(a+sum(q));
    end
    return;
end
logq=cell(1,nT);
for k=1:nT, logq{k}=log(max(qall{k},1e-300)); end
nDmax=max([0,cand{:}]);
if nDmax==0, return; end

acc=-inf(nT,nDmax); acc0=-inf(1,nT);
Zsum=-inf; best=-inf; nEv=0;
lp0=log(max(1e-12,1-Pd)); lp1=log(max(1e-12,Pd)); llam=log(lam);

cap=20000;
sk=zeros(cap,1); sl=zeros(cap,1);
su=false(cap,nDmax+1); sa=zeros(cap,nT);
top=1; sk(1)=1; sl(1)=0; su(1,:)=false; sa(1,:)=0;

while top>=1
    ck=sk(top); lw=sl(top); us=su(top,:); as=sa(top,:);
    top=top-1;
    if nEv>=4000, break; end
    if ck>nT
        nEv=nEv+1; Zsum=lse(Zsum,lw);
        if lw>best, best=lw; end
        for k2=1:nT
            j=as(k2);
            if j>0, acc(k2,j)=lse(acc(k2,j),lw); else, acc0(k2)=lse(acc0(k2),lw); end
        end
        continue;
    end
    k=ck;
    nwl = lw + lp0;
    if nwl >= best-45 && top < cap-10
        top=top+1; sk(top)=ck+1; sl(top)=nwl; su(top,:)=us; sa(top,:)=as; sa(top,k)=0;
    end
    for jj=1:numel(cand{k})
        j=cand{k}(jj);
        if us(j), continue; end
        nwl = lw + lp1 + logq{k}(jj) - llam;
        if nwl < best-45 || top >= cap-10, continue; end
        top=top+1; sk(top)=ck+1; sl(top)=nwl;
        su(top,:)=us; su(top,j)=true; sa(top,:)=as; sa(top,k)=j;
    end
end

if ~isfinite(Zsum), return; end
for k=1:nT
    beta{k}=zeros(1,numel(cand{k}));
    for jj=1:numel(cand{k})
        v=acc(k,cand{k}(jj));
        if isfinite(v), beta{k}(jj)=exp(v-Zsum); end
    end
    beta0(k)=exp(min(0,acc0(k)-Zsum));
end
end

function y=lse(a,b)
if a==-inf, y=b; return; end
if b==-inf, y=a; return; end
m=max(a,b); y=m+log1p(exp(min(a,b)-m));
end
