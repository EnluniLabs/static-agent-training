#pragma once
// Physical grid adapter only; no goal-directed learning or hints to the controller.
template<int bits,int slots=maximum_regions> class SGrid2D {
 int position,goal,remaining=12,iteration=0;const int* moves;bool live_unlimited=false;int live_actions=0;
 static int balanced(int v){int a=std::abs(v);return ((a&32)<<1)|(a&31)|(v>0?128:v<0?32:0);}
 public:
 SGrid2D(int start,int target,const int* motor):position(start),goal(target),moves(motor){}
 // Interactive-only controls; historical evaluation never calls these.
 void live_mode(bool unlimited){live_unlimited=unlimited;}
 void live_goal(int target){goal=target;remaining=12;live_actions=0;}
 void live_position(int start){position=start;remaining=12;live_actions=0;iteration=0;}
 int location()const{return position;}int actions_taken()const{return live_unlimited?live_actions:12-remaining;}bool success()const{return goal>=0&&position==goal;}bool done()const{return (!live_unlimited&&remaining==0)||success();}
 int measurement()const{int x=position%7-3,y=position/7-3,gx=goal%7-3,gy=goal/7-3,cells=0;const int dx[]={-1,1,0,0},dy[]={0,0,-1,1};for(int i=0;i<4;++i){int xx=x+dx[i],yy=y+dy[i];int v=(xx< -3||xx>3||yy< -3||yy>3)?2:int(goal>=0&&xx==gx&&yy==gy);cells=(cells<<2)|v;}return goal<0?cells:(balanced(gx-x)<<16)|(balanced(gy-y)<<8)|cells;}
 struct Feedback{int observation=-1;std::array<bool,slots> recipients{};};
 Feedback interpret(const std::array<ZEmission<bits>,slots>& events,int regions,bool vote,bool explicit_modes){Feedback f;bool expects=false;for(int i=0;i<regions;++i){const auto& e=events[i];if(e.pair<0)continue;int wire=e.signal&255;bool action=explicit_modes?e.chosen_action:(wire>=112&&wire<121);if(!action){f.recipients[i]=true;expects=true;}}
 int offset=regions?iteration%regions:0;++iteration;
 for(int k=0;k<regions&&!done();++k){int i=(offset+k)%regions;const auto& e=events[i];if(e.pair<0||f.recipients[i])continue;int wire=e.signal&255;int code=moves[wire-112];int x=position%7,y=position/7;x=std::clamp(x+code/3-1,0,6);y=std::clamp(y+code%3-1,0,6);position=y*7+x;if(live_unlimited)++live_actions;else --remaining;}
 if(expects)f.observation=measurement();return f;}
};
