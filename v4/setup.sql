begin;
create table public.v4_members (
 id uuid primary key references auth.users(id) on delete cascade,
 role text not null check(role in ('Admin','User','Suspended'))
);
create table public.v4_assets (
 id uuid primary key, kind text not null, name text not null,
 rows bigint not null, digest text not null, actor uuid not null,
 created timestamptz default now() not null
);
create table public.v4_publications (
 id bigint generated always as identity primary key,
 asset uuid not null references public.v4_assets, actor uuid not null,
 created timestamptz default now() not null
);
alter table public.v4_members enable row level security;
alter table public.v4_assets enable row level security;
alter table public.v4_publications enable row level security;
revoke all on public.v4_members, public.v4_assets, public.v4_publications from anon, authenticated;
grant select, insert, update on public.v4_members to service_role;
grant select, insert on public.v4_assets, public.v4_publications to service_role;
insert into storage.buckets(id,name,public) values ('somalia-v4','somalia-v4',false);
commit;
-- After creating your confirmed administrator in Authentication > Users, run separately:
-- insert into public.v4_members values ('YOUR-ADMIN-UUID','Admin');
